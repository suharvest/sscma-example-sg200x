#include "result_payload.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include <debug_stream.h>

#include "json.hpp"

namespace rehab {

using json = nlohmann::json;

namespace {

struct Bone {
    int a;
    int b;
};

constexpr Bone kBlazePose33Skeleton[] = {
    {11, 12}, {23, 24}, {11, 23}, {12, 24},
    {11, 13}, {13, 15}, {12, 14}, {14, 16},
    {23, 25}, {25, 27}, {24, 26}, {26, 28},
    {27, 29}, {29, 31}, {27, 31}, {28, 30}, {30, 32}, {28, 32},
    {0, 1},   {1, 2},   {2, 3},   {3, 7},   {0, 4},   {4, 5},   {5, 6}, {6, 8}, {9, 10},
    {15, 17}, {15, 19}, {15, 21}, {17, 19},
    {16, 18}, {16, 20}, {16, 22}, {18, 20},
};

constexpr Bone kCoco17Skeleton[] = {
    {0, 1}, {0, 2}, {1, 3}, {2, 4},
    {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10},
    {5, 11}, {6, 12}, {11, 12},
    {11, 13}, {13, 15}, {12, 14}, {14, 16},
};

float jointAngleDeg(const Keypoint& a, const Keypoint& b, const Keypoint& c, float thres) {
    if (a.conf < thres || b.conf < thres || c.conf < thres) return -1.0f;
    const float bax = a.x - b.x;
    const float bay = a.y - b.y;
    const float bcx = c.x - b.x;
    const float bcy = c.y - b.y;
    const float mag_ba = std::sqrt(bax * bax + bay * bay);
    const float mag_bc = std::sqrt(bcx * bcx + bcy * bcy);
    if (mag_ba < 1e-3f || mag_bc < 1e-3f) return -1.0f;
    float cos_v = (bax * bcx + bay * bcy) / (mag_ba * mag_bc);
    cos_v = std::max(-1.0f, std::min(1.0f, cos_v));
    return std::acos(cos_v) * 180.0f / 3.14159265358979323846f;
}

json skeletonGroupsJson(const PayloadContext& ctx, bool normalize) {
    json groups = json::array();
    const float sw = static_cast<float>(std::max(1, ctx.stream_w));
    const float sh = static_cast<float>(std::max(1, ctx.stream_h));

    for (const auto& subj : ctx.subjects) {
        const int n_kpt = static_cast<int>(subj.keypoints.size());
        if (n_kpt == 0) continue;

        std::vector<debug_stream_box_t> pts_px;
        std::vector<int> compact(static_cast<size_t>(n_kpt), -1);
        pts_px.reserve(static_cast<size_t>(n_kpt));

        for (int i = 0; i < n_kpt; ++i) {
            const auto& kp = subj.keypoints[static_cast<size_t>(i)];
            if (kp.conf < ctx.kpt_threshold) continue;
            compact[static_cast<size_t>(i)] = static_cast<int>(pts_px.size());
            pts_px.push_back({kp.x, kp.y, 0.0f, 0.0f, kp.conf, std::string()});
        }
        if (pts_px.empty()) continue;

        debug_stream_letterbox_to_display(pts_px, ctx.infer_w, ctx.infer_h,
                                          ctx.stream_w, ctx.stream_h);

        json points = json::array();
        for (auto& p : pts_px) {
            p.x = std::clamp(p.x, 0.0f, sw);
            p.y = std::clamp(p.y, 0.0f, sh);
            if (normalize) {
                points.push_back({std::round(p.x / sw * 10000.0f) / 10000.0f,
                                  std::round(p.y / sh * 10000.0f) / 10000.0f});
            } else {
                points.push_back({std::round(p.x * 10.0f) / 10.0f,
                                  std::round(p.y * 10.0f) / 10.0f});
            }
        }

        json edges = json::array();
        const Bone* table = (n_kpt >= 33) ? kBlazePose33Skeleton : kCoco17Skeleton;
        const size_t table_len = (n_kpt >= 33)
                                     ? sizeof(kBlazePose33Skeleton) / sizeof(kBlazePose33Skeleton[0])
                                     : sizeof(kCoco17Skeleton) / sizeof(kCoco17Skeleton[0]);
        for (size_t e = 0; e < table_len; ++e) {
            const int a = compact[static_cast<size_t>(table[e].a)];
            const int b = compact[static_cast<size_t>(table[e].b)];
            if (a >= 0 && b >= 0) edges.push_back({a, b});
        }

        json group;
        group["points"] = std::move(points);
        group["edges"] = std::move(edges);
        group["color"] = "#38bdf8";
        groups.push_back(std::move(group));
    }
    return groups;
}

json kinematicsJson(const PayloadContext& ctx) {
    json k = json::object();
    if (ctx.subjects.empty()) return k;
    const auto& pts = ctx.subjects.front().keypoints;
    const float th = ctx.kpt_threshold;
    const int n = static_cast<int>(pts.size());
    if (n >= 33) {
        const float l_elbow = jointAngleDeg(pts[11], pts[13], pts[15], th);
        const float r_elbow = jointAngleDeg(pts[12], pts[14], pts[16], th);
        const float l_knee = jointAngleDeg(pts[23], pts[25], pts[27], th);
        const float r_knee = jointAngleDeg(pts[24], pts[26], pts[28], th);
        if (l_elbow >= 0.0f) k["left_elbow_deg"] = std::round(l_elbow * 10.0f) / 10.0f;
        if (r_elbow >= 0.0f) k["right_elbow_deg"] = std::round(r_elbow * 10.0f) / 10.0f;
        if (l_knee >= 0.0f) k["left_knee_deg"] = std::round(l_knee * 10.0f) / 10.0f;
        if (r_knee >= 0.0f) k["right_knee_deg"] = std::round(r_knee * 10.0f) / 10.0f;
    } else if (n >= 17) {
        const float l_elbow = jointAngleDeg(pts[5], pts[7], pts[9], th);
        const float r_elbow = jointAngleDeg(pts[6], pts[8], pts[10], th);
        const float l_knee = jointAngleDeg(pts[11], pts[13], pts[15], th);
        const float r_knee = jointAngleDeg(pts[12], pts[14], pts[16], th);
        if (l_elbow >= 0.0f) k["left_elbow_deg"] = std::round(l_elbow * 10.0f) / 10.0f;
        if (r_elbow >= 0.0f) k["right_elbow_deg"] = std::round(r_elbow * 10.0f) / 10.0f;
        if (l_knee >= 0.0f) k["left_knee_deg"] = std::round(l_knee * 10.0f) / 10.0f;
        if (r_knee >= 0.0f) k["right_knee_deg"] = std::round(r_knee * 10.0f) / 10.0f;
    }
    return k;
}

json statusCardJson(const PayloadContext& ctx, const json& kin) {
    json metrics = json::array();
    metrics.push_back({{"k", "People"}, {"v", std::to_string(ctx.subjects.size())}});
    metrics.push_back({{"k", "Joints"}, {"v", std::to_string(ctx.num_keypoints)}});
    auto push_deg = [&](const char* key, const char* label) {
        if (kin.contains(key)) {
            char buf[24];
            std::snprintf(buf, sizeof(buf), "%.0f°", kin[key].get<float>());
            metrics.push_back({{"k", label}, {"v", std::string(buf)}});
        }
    };
    push_deg("left_elbow_deg", "L Elbow");
    push_deg("right_elbow_deg", "R Elbow");
    push_deg("left_knee_deg", "L Knee");
    push_deg("right_knee_deg", "R Knee");

    json card;
    card["title"] = ctx.subjects.empty() ? "NO SUBJECT" : "REHAB POSE";
    card["tone"] = ctx.subjects.empty() ? "warn" : "ok";
    card["metrics"] = std::move(metrics);
    return card;
}

}  // namespace

std::string buildResultJson(const PayloadContext& ctx) {
    json j;
    j["timestamp"] = ctx.timestamp_ms;
    j["frame_id"] = ctx.frame_id;
    j["inference_time_ms"] = static_cast<int>(ctx.inference_time_ms + 0.5f);
    j["person_count"] = ctx.subjects.size();
    j["num_keypoints"] = ctx.num_keypoints;
    const json kin = kinematicsJson(ctx);
    j["kinematics"] = kin;
    j["keypoints"] = skeletonGroupsJson(ctx, true);
    return j.dump();
}

std::string buildDebugExtraJson(const PayloadContext& ctx) {
    json j;
    const json kin = kinematicsJson(ctx);
    j["person_count"] = ctx.subjects.size();
    j["num_keypoints"] = ctx.num_keypoints;
    j["kinematics"] = kin;
    j["keypoints"] = skeletonGroupsJson(ctx, false);
    j["status_card"] = statusCardJson(ctx, kin);
    const std::string doc = j.dump();
    if (doc.size() >= 2 && doc.front() == '{' && doc.back() == '}') {
        return doc.substr(1, doc.size() - 2);
    }
    return std::string();
}

}  // namespace rehab
