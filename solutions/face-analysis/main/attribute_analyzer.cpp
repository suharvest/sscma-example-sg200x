#include "attribute_analyzer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#define TAG "AttributeAnalyzer"

// Least-squares similarity transform (rotation + scale + translation, no shear/shear).
// Solves: [a -b tx; b a ty] * (x,y,1)^T = (x',y')^T from N >= 2 correspondences.
// Replaces cv::estimateAffinePartial2D which needs calib3d (not in reCamera SDK OpenCV 4.5).
static bool solveSimilarity2D(const float src[10], const float dst[10], cv::Mat& M_out) {
    const int N = 5;
    double ata[4][4] = {0};
    double atb[4] = {0};
    for (int i = 0; i < N; i++) {
        double sx = src[i * 2], sy = src[i * 2 + 1];
        double dx = dst[i * 2], dy = dst[i * 2 + 1];
        double r1[4] = {sx, -sy, 1, 0};
        double r2[4] = {sy, sx, 0, 1};
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
                ata[j][k] += r1[j] * r1[k] + r2[j] * r2[k];
            }
            atb[j] += r1[j] * dx + r2[j] * dy;
        }
    }
    // Solve 4x4 linear system via Gaussian elimination with partial pivoting
    double aug[4][5];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++)
            aug[i][j] = ata[i][j];
        aug[i][4] = atb[i];
    }
    for (int i = 0; i < 4; i++) {
        int pivot = i;
        for (int k = i + 1; k < 4; k++)
            if (std::abs(aug[k][i]) > std::abs(aug[pivot][i]))
                pivot = k;
        if (std::abs(aug[pivot][i]) < 1e-9)
            return false;
        if (pivot != i)
            std::swap(aug[i], aug[pivot]);
        for (int k = i + 1; k < 4; k++) {
            double f = aug[k][i] / aug[i][i];
            for (int j = i; j < 5; j++)
                aug[k][j] -= f * aug[i][j];
        }
    }
    double x[4];
    for (int i = 3; i >= 0; i--) {
        double sum = aug[i][4];
        for (int j = i + 1; j < 4; j++)
            sum -= aug[i][j] * x[j];
        x[i] = sum / aug[i][i];
    }
    double a = x[0], b = x[1], tx = x[2], ty = x[3];
    M_out = cv::Mat(2, 3, CV_64F);
    M_out.at<double>(0, 0) = a;
    M_out.at<double>(0, 1) = -b;
    M_out.at<double>(0, 2) = tx;
    M_out.at<double>(1, 0) = b;
    M_out.at<double>(1, 1) = a;
    M_out.at<double>(1, 2) = ty;
    return true;
}

namespace face_analysis {

bool AttributeAnalyzer::init(const std::string& genderage_model,
                              const std::string& emotion_model,
                              const std::string& landmark_model) {
    // Initialize AGR runner
    if (!genderage_model.empty()) {
        MA_LOGI(TAG, "Loading AGR model: %s", genderage_model.c_str());

        // InsightFace genderage normalization: (pixel - 127.5) / 127.5 → input in [-1, 1].
        // Previously used ImageNet mean/std, which kept the input distribution off and
        // collapsed the continuous age regression head to its bias (always ~35 years).
        agr_runner_.setPreprocess(127.5f, 127.5f, 127.5f,
                                  1.0f / 127.5f,
                                  1.0f / 127.5f,
                                  1.0f / 127.5f);

        if (!agr_runner_.init(genderage_model)) {
            MA_LOGE(TAG, "Failed to init AGR runner");
            return false;
        }

        MA_LOGI(TAG, "AGR model loaded, input size: %d", agr_runner_.inputSize());
        genderage_ready_ = true;
    }

    // Initialize Emotion runner
    if (!emotion_model.empty()) {
        MA_LOGI(TAG, "Loading Emotion model: %s", emotion_model.c_str());

        // HSEmotion enet_b0_8: ImageNet normalization on RGB
        // mean=(0.485, 0.456, 0.406)*255, scale=1/(std*255)
        emotion_runner_.setPreprocess(123.675f, 116.28f, 103.53f,
                                      1.0f / (0.229f * 255.0f),
                                      1.0f / (0.224f * 255.0f),
                                      1.0f / (0.225f * 255.0f));

        if (!emotion_runner_.init(emotion_model)) {
            MA_LOGE(TAG, "Failed to init Emotion runner");
        } else {
            MA_LOGI(TAG, "Emotion model loaded, input size: %d", emotion_runner_.inputSize());
            emotion_ready_ = true;
        }
    }

    // Initialize Landmark runner (PFLD 5-point)
    if (!landmark_model.empty()) {
        MA_LOGI(TAG, "Loading Landmark model: %s", landmark_model.c_str());

        // PFLD: mean=127.5, scale=1/127.5 -> [-1,1]
        landmark_runner_.setPreprocess(127.5f, 127.5f, 127.5f,
                                      1.0f / 127.5f,
                                      1.0f / 127.5f,
                                      1.0f / 127.5f);
        landmark_runner_.setCropScale(1.5f);

        if (!landmark_runner_.init(landmark_model)) {
            MA_LOGE(TAG, "Failed to init Landmark runner");
        } else {
            MA_LOGI(TAG, "Landmark model loaded, input size: %d", landmark_runner_.inputSize());
            landmark_ready_ = true;
        }
    }

    return genderage_ready_;
}

std::vector<AnalyzedFace> AttributeAnalyzer::analyzeAll(
    ma_img_t* full_frame,
    const std::vector<FaceInfo>& faces) {

    std::vector<AnalyzedFace> results;
    results.reserve(faces.size());

    if (!full_frame || !full_frame->data || full_frame->width <= 0 || full_frame->height <= 0) {
        return results;
    }

    const uint8_t* frame_ptr = static_cast<const uint8_t*>(full_frame->data);
    const int fw = full_frame->width;
    const int fh = full_frame->height;

    const EvidenceConfig& ev_cfg = evidence_.config();

    for (const auto& face : faces) {
        AnalyzedFace analyzed;
        analyzed.face = face;

        // FaceInfo::id is the track id by the time it gets here (main.cpp runs
        // FaceTracker::update before calling us).
        const int tid = face.id;

        // Quality gate, before any crop or inference: a face this small is
        // interpolation artefacts once it reaches a 224x224 classifier input,
        // and letting it vote would poison the track's accumulated evidence.
        // Skipping it also buys back the inference time.
        if (!passesGate(face, fw, fh, ev_cfg)) {
            analyzed.attributes.gated = true;
            const Verdict v = evidence_.verdict(tid, AttributeEvidence::HEAD_RACE);
            analyzed.attributes.evidence_frames = v.frames;
            analyzed.attributes.stable = v.stable;
            results.push_back(analyzed);
            continue;
        }

        // Convert normalized bbox to pixel coordinates
        float x1 = face.x * fw;
        float y1 = face.y * fh;
        float x2 = (face.x + face.w) * fw;
        float y2 = (face.y + face.h) * fh;

        // AGR inference
        if (genderage_ready_) {
            AgeGenderRaceResult agr;
            bool agr_ok = false;

            // Try landmark-based alignment first if landmark model is loaded
            if (landmark_ready_ && !agr_runner_.isDex()) {
                LandmarkResult lm;
                if (landmark_runner_.infer(frame_ptr, fw, fh, x1, y1, x2, y2, lm) && lm.ok) {
                    const int aligned_size = agr_runner_.inputSize();

                    // ArcFace canonical 5-point template for 112x112, scaled to the AGR input size
                    // Original ArcFace dst_pts (112x112): left_eye=(38.2946,51.6963), right_eye=(73.5318,51.5014),
                    //   nose=(56.0252,71.7366), left_mouth=(41.5493,92.3655), right_mouth=(70.7299,92.2041)
                    const float s = (float)aligned_size / 112.0f;
                    const float arcface_dst[10] = {
                        38.2946f * s, 51.6963f * s,  // left_eye
                        73.5318f * s, 51.5014f * s,  // right_eye
                        56.0252f * s, 71.7366f * s,  // nose_tip
                        41.5493f * s, 92.3655f * s,  // left_mouth
                        70.7299f * s, 92.2041f * s   // right_mouth
                    };

                    // Build src points from detected landmarks
                    std::vector<cv::Point2f> src_pts, dst_pts;
                    for (int i = 0; i < 5; ++i) {
                        src_pts.emplace_back(lm.pts[i * 2], lm.pts[i * 2 + 1]);
                        dst_pts.emplace_back(arcface_dst[i * 2], arcface_dst[i * 2 + 1]);
                    }

                    // Estimate similarity transform (replaces cv::estimateAffinePartial2D
                    // which needs calib3d -- not in reCamera's SDK OpenCV 4.5)
                    float src_arr[10], dst_arr[10];
                    for (int i = 0; i < 5; i++) {
                        src_arr[i * 2] = src_pts[i].x;
                        src_arr[i * 2 + 1] = src_pts[i].y;
                        dst_arr[i * 2] = dst_pts[i].x;
                        dst_arr[i * 2 + 1] = dst_pts[i].y;
                    }
                    cv::Mat M;
                    bool ok = solveSimilarity2D(src_arr, dst_arr, M);
                    if (ok) {
                        // Warp aligned face from full frame
                        cv::Mat frame_mat(fh, fw, CV_8UC3, const_cast<uint8_t*>(frame_ptr));
                        cv::Mat aligned(aligned_size, aligned_size, CV_8UC3);
                        cv::warpAffine(frame_mat, aligned, M, cv::Size(aligned_size, aligned_size),
                                      cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));

                        // Run AGR on the model-sized aligned RGB image
                        agr_ok = agr_runner_.inferOnAlignedRgb(aligned.data, agr) && agr.ok;
                    }
                }
            }

            // Fallback to bbox-based crop if landmark alignment failed or not loaded
            if (!agr_ok) {
                agr_ok = agr_runner_.infer(frame_ptr, fw, fh, x1, y1, x2, y2, agr) && agr.ok;
            }

            if (agr_ok) {
                agr_is_fairface_ = agr.is_fairface;
                agr_is_dex_ = agr.is_dex;
                if (agr.is_fairface) {
                    // Feed the distributions to the track's evidence rather than
                    // publishing this frame's argmax. The write-back happens
                    // below, off the accumulated verdict.
                    evidence_.add(tid, AttributeEvidence::HEAD_RACE, agr.race_probs, 7);
                    evidence_.add(tid, AttributeEvidence::HEAD_GENDER, agr.gender_probs, 2);
                    evidence_.add(tid, AttributeEvidence::HEAD_AGE, agr.age_probs, 9);
                } else if (agr.is_dex) {
                    // Gender (and optional 110-dim Race): accumulate into the track's evidence.
                    evidence_.add(tid, AttributeEvidence::HEAD_GENDER, agr.gender_probs, 2);
                    if (agr.race >= 0) {
                        evidence_.add(tid, AttributeEvidence::HEAD_RACE, agr.race_probs, 7);
                    }

                    // Age: EMA over frames whose DEX variance passes the gate.
                    // An unreliable frame neither seeds nor moves the track.
                    if (agr.age_variance <= dex_cfg_.max_variance) {
                        auto& st = age_tracks_[tid];
                        if (st.update_count == 0) {
                            st.smoothed_age = agr.continuous_age_float;
                        } else {
                            const float a = dex_cfg_.ema_alpha;
                            st.smoothed_age = a * st.smoothed_age + (1.0f - a) * agr.continuous_age_float;
                        }
                        st.update_count++;
                        st.age_confidence = agr.age_score;
                    }
                } else {
                    // InsightFace: continuous age regression, no per-class
                    // distribution to accumulate -- single-frame result stands.
                    analyzed.attributes.is_fairface = false;
                    analyzed.attributes.gender = (agr.gender == 1) ? "male" : "female";
                    analyzed.attributes.gender_confidence = agr.gender_score;
                    analyzed.attributes.age_continuous = agr.age;
                    analyzed.attributes.age_label = std::to_string(agr.age);
                    analyzed.attributes.age_confidence = agr.age_score;
                }
            }
        }

        // Emotion inference (rate-limited via emotion_interval_).
        // On a skipped frame nothing is added; the verdict below still reports
        // this track's accumulated emotion, which is what the old IoU cache was
        // trying to approximate.
        if (emotion_ready_ && (frame_counter_ % emotion_interval_) == 0) {
            EmotionResult emo;
            if (emotion_runner_.infer(frame_ptr, fw, fh, x1, y1, x2, y2, emo) && emo.ok &&
                emo.emotion >= 0 && emo.emotion < 8) {
                // Vote with the FULL softmax, so an uncertain frame carries
                // proportionally less weight than a confident one -- the same
                // contract the three FairFace heads accumulate under. Older
                // EmotionRunner builds exposed only argmax + peak probability;
                // if a model ever reports fewer classes than the head declares,
                // fall back to placing that peak on the winning class rather
                // than voting with a partly-zero vector.
                if (emo.n_probs == kEmotionClassCount) {
                    evidence_.add(tid, AttributeEvidence::HEAD_EMOTION,
                                  emo.probs, kEmotionClassCount);
                } else {
                    float probs[kEmotionClassCount] = {};
                    probs[emo.emotion] = emo.score;
                    evidence_.add(tid, AttributeEvidence::HEAD_EMOTION,
                                  probs, kEmotionClassCount);
                }
            }
        }

        // One frame counted for this track, after every add() for it.
        evidence_.bumpFrame(tid);

        // Write back accumulated verdicts, not this frame's argmax.
        if (agr_is_fairface_) {
            const Verdict vr = evidence_.verdict(tid, AttributeEvidence::HEAD_RACE);
            const Verdict vg = evidence_.verdict(tid, AttributeEvidence::HEAD_GENDER);
            const Verdict va = evidence_.verdict(tid, AttributeEvidence::HEAD_AGE);

            analyzed.attributes.is_fairface = true;
            if (vr.index >= 0) {
                analyzed.attributes.race_bin = vr.index;
                analyzed.attributes.race_label = getRaceLabel(vr.index);
                analyzed.attributes.race_confidence = vr.confidence;
            }
            if (vg.index >= 0) {
                analyzed.attributes.gender = (vg.index == 1) ? "male" : "female";
                analyzed.attributes.gender_confidence = vg.confidence;
            }
            if (va.index >= 0) {
                analyzed.attributes.age_bin = va.index;
                analyzed.attributes.age_label = getAgeBinLabel(va.index);
                analyzed.attributes.age_confidence = va.confidence;
            }
        } else if (agr_is_dex_) {
            analyzed.attributes.is_fairface = false;
            analyzed.attributes.is_dex = true;
            const Verdict vr = evidence_.verdict(tid, AttributeEvidence::HEAD_RACE);
            if (vr.index >= 0) {
                analyzed.attributes.race_bin = vr.index;
                analyzed.attributes.race_label = getRaceLabel(vr.index);
                analyzed.attributes.race_confidence = vr.confidence;
            }
            const Verdict vg = evidence_.verdict(tid, AttributeEvidence::HEAD_GENDER);
            if (vg.index >= 0) {
                analyzed.attributes.gender = (vg.index == 1) ? "male" : "female";
                analyzed.attributes.gender_confidence = vg.confidence;
            }
            const auto it = age_tracks_.find(tid);
            if (it != age_tracks_.end() && it->second.update_count > 0) {
                const int age = (int)std::lround(it->second.smoothed_age);
                analyzed.attributes.age_continuous = age;
                analyzed.attributes.age_bin = ageToFairFaceBin(age);
                analyzed.attributes.age_label = std::to_string(age);
                analyzed.attributes.age_confidence = it->second.age_confidence;
            }
        }

        const Verdict ve = evidence_.verdict(tid, AttributeEvidence::HEAD_EMOTION);
        if (ve.index >= 0) {
            analyzed.attributes.has_emotion = true;
            analyzed.attributes.emotion = static_cast<Emotion>(ve.index);
            analyzed.attributes.emotion_confidence = ve.confidence;
            analyzed.attributes.emotion_probs.fill(0.f);
            evidence_.shares(tid, AttributeEvidence::HEAD_EMOTION,
                             analyzed.attributes.emotion_probs.data(), 8);
        }

        analyzed.attributes.evidence_frames = ve.frames;
        analyzed.attributes.stable = ve.stable;

        results.push_back(analyzed);
    }

    ++frame_counter_;
    return results;
}

}  // namespace face_analysis
