#include "sdslam/core/map.h"

#include <algorithm>

namespace sdslam {

void Map::setReference(const KeyframePtr& keyframe) {
    std::lock_guard<std::mutex> lock(mutex_);
    reference_ = keyframe;
}

KeyframePtr Map::reference() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reference_;
}

int Map::addKeyframe(const KeyframePtr& keyframe) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!keyframe) {
        return -1;
    }
    if (keyframe->id < 0) {
        keyframe->id = static_cast<int>(keyframes_.size());
    }
    keyframes_.push_back(keyframe);
    return keyframe->id;
}

std::vector<KeyframePtr> Map::keyframes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return keyframes_;
}

KeyframePtr Map::keyframe(int id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& keyframe : keyframes_) {
        if (keyframe->id == id) {
            return keyframe;
        }
    }
    return nullptr;
}

size_t Map::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return keyframes_.size();
}

void Map::updatePose(int id, const SE3& T_wc) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& keyframe : keyframes_) {
        if (keyframe->id == id) {
            keyframe->T_wc = T_wc;
            return;
        }
    }
}

}  // namespace sdslam
