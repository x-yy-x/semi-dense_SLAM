#include "sdslam/frontend/tracker.h"

namespace sdslam {

bool MockTracker::track(const Frame& frame,
                        const Keyframe& reference,
                        const SE3& prior,
                        SE3* pose,
                        TrackStats* stats) {
    (void)frame;      // 占位实现不读取图像
    (void)reference;  // 占位实现不读取参考帧
    if (!pose) {
        return false;
    }
    *pose = prior;
    if (stats) {
        stats->n_pixels = 0;
        stats->mean_residual = 0.0;
        stats->inlier_ratio = 0.0;
    }
    return true;
}

}  // namespace sdslam
