// Just enough of the SDK header for detector.h and person_tracker.cpp to compile on a host.
#pragma once

struct ma_img_t;

namespace ma {
class Model;
namespace engine {
class EngineCVI {};
}  // namespace engine
namespace model {
class Detector;
}  // namespace model
}  // namespace ma

#define MA_LOGI(...) ((void)0)
#define MA_LOGV(...) ((void)0)
