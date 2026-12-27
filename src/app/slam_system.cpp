#include "sdslam/app/slam_system.h"

#include <cmath>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>

#include <Eigen/Geometry>

#include "sdslam/core/geometry.h"

namespace sdslam {

SlamSystem::SlamSystem(std::unique_ptr<Tracker> tracker,
                       std::unique_ptr<Mapper> mapper,
                       std::unique_ptr<Backend> backend)
    : tracker_(std::move(tracker)),
      mapper_(std::move(mapper)),
      backend_(std::move(backend)) {}

KeyframePtr SlamSystem::makeInitialKeyframe(const Frame& frame) const {
    auto keyframe = std::make_shared<Keyframe>();
    keyframe->timestamp = frame.timestamp;
    keyframe->T_wc = SE3::Identity();
    keyframe->scale = 1.0;
    keyframe->pyramid.push_back(frame.gray.clone());
    keyframe->depth =
        makeConstantDepth(frame.gray.cols, frame.gray.rows, 1.0f, 0.1f);
    return keyframe;
}

void SlamSystem::appendPose(double timestamp, const SE3& pose) {
    const auto ref = map_.reference();
    SE3 local = ref->T_wc.inverse() * pose;
    local.translation() /= ref->scale;
    anchors_.push_back({ref, local});
    trajectory_.emplace_back(timestamp, pose);
}

bool SlamSystem::processFrame(const Frame& frame, SE3* pose,
                              TrackStats* stats) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++frames_;
    timing_ = {};
    auto tick = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        const auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now-tick).count();
        tick = now;
        return ms;
    };

    if (!map_.reference()) {
        // 首帧交给 Mapper 初始化；默认实现会生成常数深度关键帧，
        // 真实建图模块可覆盖 initialize() 建立自己的深度先验。
        KeyframePtr keyframe = mapper_->initialize(frame, SE3::Identity());
        if (!keyframe) {
            keyframe = makeInitialKeyframe(frame);
        }
        keyframe->T_wc = SE3::Identity();
        if (keyframe->scale <= 0.0) {
            keyframe->scale = 1.0;
        }
        map_.addKeyframe(keyframe);
        map_.setReference(keyframe);
        timing_.mapping_ms = elapsed();
        backend_->addKeyframe(keyframe);
        timing_.backend_ms = elapsed();
        appendPose(frame.timestamp, SE3::Identity());
        state_ = TrackingState::kTracking;
        if (pose) {
            *pose = SE3::Identity();
        }
        if (stats) {
            *stats = TrackStats{};
        }
        return true;
    }

    const KeyframePtr reference = map_.reference();
    if (!reference) {
        state_ = TrackingState::kLost;
        if (pose) {
            *pose = last_pose_;
        }
        return false;
    }

    // 常数速度模型只用于给前端一个初值；具体跟踪由 Tracker 决定。
    SE3 prior = last_pose_;
    if (frames_ > 2 && state_ == TrackingState::kTracking) {
        const SE3 velocity = last_pose_ * previous_pose_.inverse();
        prior = velocity * last_pose_;
    }

    SE3 tracked_pose = prior;
    TrackStats track_stats;
    const bool success =
        tracker_->track(frame, *reference, prior, &tracked_pose, &track_stats);

    if (stats) {
        *stats = track_stats;
    }

    timing_.track_ms = elapsed();
    if (!success) {
        ++lost_;
        state_ = TrackingState::kLost;
        appendPose(frame.timestamp, last_pose_);
        if (pose) {
            *pose = last_pose_;
        }
        return false;
    }

    previous_pose_ = last_pose_;
    last_pose_ = tracked_pose;
    state_ = TrackingState::kTracking;

    if (track_stats.rotation_only) {
        appendPose(frame.timestamp, tracked_pose);
        if (pose) *pose = tracked_pose;
        return true;
    }

    // 回环后参考关键帧的 scale 可能不再是 1；系统把当前尺度随位姿一起传给建图器。
    const double reference_scale =
        reference->scale > 1e-9 ? reference->scale : 1.0;
    const Sim3 tracked_sim3 = sim3FromSE3(tracked_pose, reference_scale);
    mapper_->update(frame, tracked_sim3);
    auto keyframe = mapper_->process(frame, tracked_sim3, *reference);
    timing_.mapping_ms = elapsed();
    if (keyframe) {
        map_.addKeyframe(keyframe);
        map_.setReference(keyframe);
        backend_->addKeyframe(keyframe);
        if (backend_->detectLoop(*keyframe)) {
            backend_->optimize();
            if (!backend_->lastOptimizationApplied()) ++rejected_loops_;
            else {
                ++loops_;
                // 只计入通过几何一致性检查并实际写回的 BA。
                if (auto ba = backend_->globalBundleAdjustment(); ba && ba->applied) {
                    last_ba_ = *ba;
                    ++ba_runs_;
                }
                // 位姿图/BA 修正了当前关键帧，跟踪器下一帧的先验也要跟着更新。
                tracked_pose = keyframe->T_wc;
                last_pose_ = tracked_pose;
                previous_pose_ = last_pose_;

                // 不能只替换关键帧时间戳，它们之间的普通帧和 LOST 占位也属于同一局部系。
                for (size_t i = 0; i < anchors_.size(); ++i) {
                    const auto& anchor = anchors_[i];
                    auto& corrected = trajectory_[i].second;
                    corrected.linear() = anchor.key->T_wc.linear() * anchor.local.linear();
                    corrected.translation() = anchor.key->transformToWorld(anchor.local.translation());
                }
            }
        }
        timing_.backend_ms = elapsed();
    }

    appendPose(frame.timestamp, tracked_pose);
    if (pose) {
        *pose = tracked_pose;
    }
    return true;
}

void SlamSystem::saveTrajectory(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::filesystem::path target(path);
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path());
    }
    std::ofstream stream(path);
    if (!stream) {
        return;
    }
    for (const auto& item : trajectory_) {
        const SE3& pose = item.second;
        const Eigen::Quaterniond quaternion(pose.rotation());
        stream << std::fixed << std::setprecision(6) << item.first << ' '
               << pose.translation().x() << ' ' << pose.translation().y()
               << ' ' << pose.translation().z() << ' ' << quaternion.x() << ' '
               << quaternion.y() << ' ' << quaternion.z() << ' '
               << quaternion.w() << '\n';
    }
}

SlamStats SlamSystem::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    SlamStats result;
    result.timing = timing_;
    result.frames = frames_;
    result.keyframes = static_cast<int>(map_.size());
    result.loops = loops_;
    result.rejected_loops = rejected_loops_;
    result.lost = lost_;
    result.ba_runs = ba_runs_;
    result.last_ba = last_ba_;
    result.state = state_;
    return result;
}

}  // namespace sdslam
