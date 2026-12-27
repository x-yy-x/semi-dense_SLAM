#pragma once

#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "sdslam/backend/backend.h"
#include "sdslam/core/map.h"
#include "sdslam/frontend/tracker.h"
#include "sdslam/mapping/mapper.h"

namespace sdslam {

enum class TrackingState {
    kInitializing,
    kTracking,
    kLost,
};

struct FrameTimes {
    double track_ms = 0, mapping_ms = 0, backend_ms = 0;
};

struct SlamStats {
    FrameTimes timing;  // 最近一帧的墙钟时间，含关键帧处理。
    int frames = 0;
    int keyframes = 0;
    int loops = 0;
    int rejected_loops = 0;
    int lost = 0;
    int ba_runs = 0;
    BAStats last_ba;
    TrackingState state = TrackingState::kInitializing;
};

// 系统门面：把采集、跟踪、建图、后端串起来，不包含任何 UI。
// 桌面 app 和后续 Android JNI 都调用 processFrame，UI 只读 trajectory/stats。
class SlamSystem {
public:
    SlamSystem(std::unique_ptr<Tracker> tracker,
               std::unique_ptr<Mapper> mapper,
               std::unique_ptr<Backend> backend);

    // 输入一帧已去畸变图像，输出位姿；跟踪失败返回 false。
    bool processFrame(const Frame& frame, SE3* pose = nullptr,
                      TrackStats* stats = nullptr);

    void saveTrajectory(const std::string& path) const;

    const std::vector<std::pair<double, SE3>>& trajectory() const {
        return trajectory_;
    }
    const Map& map() const { return map_; }
    Map& map() { return map_; }
    SlamStats stats() const;
    TrackingState state() const { return state_; }

private:
    KeyframePtr makeInitialKeyframe(const Frame& frame) const;

    std::unique_ptr<Tracker> tracker_;
    std::unique_ptr<Mapper> mapper_;
    std::unique_ptr<Backend> backend_;

    Map map_;
    SE3 last_pose_ = SE3::Identity();
    SE3 previous_pose_ = SE3::Identity();
    TrackingState state_ = TrackingState::kInitializing;

    std::vector<std::pair<double, SE3>> trajectory_;
    // 每个轨迹样本相对其当时参考关键帧保存；回环后用最新 Sim3 重建。
    struct Anchor { KeyframePtr key; SE3 local; };
    std::vector<Anchor> anchors_;
    void appendPose(double timestamp, const SE3& pose);
    FrameTimes timing_;
    int frames_ = 0;
    int lost_ = 0;
    int loops_ = 0;
    int rejected_loops_ = 0;
    int ba_runs_ = 0;
    BAStats last_ba_;
    mutable std::mutex mutex_;
};

}  // namespace sdslam
