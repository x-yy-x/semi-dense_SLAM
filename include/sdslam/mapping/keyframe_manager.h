#pragma once

#include <cstdint>
#include <optional>

#include "sdslam/mapping/depth_propagation.h"

namespace sdslam {

struct KeyframePolicyOptions {
    double translation_ratio = 0.1;
    double rotation_degrees = 8.0;
    double min_tracked_visible_fraction = 0.5;
    double max_reference_relative_sigma = 0.25;
    std::size_t min_reference_depths = 30;
    std::uint64_t min_frame_interval = 3;
};

enum class KeyframeDecisionStatus {
    kKeepReference,
    kCreate,
    kInvalidInput,
    kTooSoon,
    kInsufficientDepth,
};

struct KeyframeDecision {
    KeyframeDecisionStatus status = KeyframeDecisionStatus::kInvalidInput;
    std::size_t usable_depths = 0;
    double median_local_depth = 0.0;
    double translation_ratio = 0.0;
    double rotation_degrees = 0.0;
    bool translation_trigger = false;
    bool rotation_trigger = false;
    bool coverage_trigger = false;
};

// 只对跟踪成功帧调用。current_to_world 必须带有调用方明确给定的当前尺度。
// 平移比使用 ||t_cur-t_ref||/(ref.scale*median(Z_ref))，只统计可信 valid=1 深度。
// tracked_visible_fraction 为 A/C 明确定义的有效跟踪像素/候选像素比例，不是
// TrackStats::inlier_ratio；缺失时不使用此条件，不修改冻结的 Mapper 接口。
// 无内部缓存或计数：每次读取传入关键帧的最新位姿/尺度，间隔由调用方提供。
KeyframeDecision decideKeyframe(
    const Keyframe& reference, const Sim3& current_to_world,
    std::uint64_t frames_since_reference,
    std::optional<double> tracked_visible_fraction = std::nullopt,
    const KeyframePolicyOptions& options = KeyframePolicyOptions{});

struct KeyframeCreationOptions {
    int pyramid_levels = 4;
    std::size_t min_converged_depths = 30;
    DepthPropagationOptions propagation;
};

enum class KeyframeCreationStatus {
    kSuccess,
    kInvalidInput,
    kPropagationFailed,
    kInsufficientDepth,
};

struct KeyframeCreationResult {
    KeyframeCreationStatus status = KeyframeCreationStatus::kInvalidInput;
    KeyframePtr keyframe; // 失败为空；成功时 id=-1，编号和 Map 切换由系统负责。
    DepthPropagationStats propagation_stats;
    cv::Mat source_pixels; // 成功时返回深度来源映射，不自动复制旧滤波器的 Beta 状态。
};

// 根据已知目标位姿生成新关键帧：深拷贝 level 0、pyrDown 金字塔、传播深度。
// 时间戳须晚于参考帧；以 current_to_world 为准，不读取 Frame::T_wc。
// 不生成虚假常数深度、不提取 ORB、不写 Map；无法替代单目首帧/两视图初始化。
KeyframeCreationResult createPropagatedKeyframe(
    const Frame& frame, const Sim3& current_to_world, const Keyframe& reference,
    const CameraIntrinsics& camera_reference, const CameraIntrinsics& camera_current,
    const KeyframeCreationOptions& options = KeyframeCreationOptions{});

}  // namespace sdslam
