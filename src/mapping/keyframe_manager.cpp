#include "sdslam/mapping/keyframe_manager.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "depth_map_validation.h"
#include "geometry_validation.h"

namespace sdslam {

KeyframeDecision decideKeyframe(
    const Keyframe& reference, const Sim3& current_to_world,
    std::uint64_t frames_since_reference, std::optional<double> tracked_visible_fraction,
    const KeyframePolicyOptions& options) {
    KeyframeDecision result;
    const Sim3 reference_to_world = sim3FromSE3(reference.T_wc, reference.scale);
    if (!mapping_detail::validTransform(reference_to_world) ||
        !mapping_detail::validTransform(current_to_world) ||
        !mapping_detail::validDepthLayout(reference.depth) ||
        !std::isfinite(options.translation_ratio) || options.translation_ratio <= 0.0 ||
        !std::isfinite(options.rotation_degrees) || options.rotation_degrees <= 0.0 || options.rotation_degrees > 180.0 ||
        !std::isfinite(options.min_tracked_visible_fraction) || options.min_tracked_visible_fraction <= 0.0 ||
        options.min_tracked_visible_fraction > 1.0 ||
        !std::isfinite(options.max_reference_relative_sigma) || options.max_reference_relative_sigma <= 0.0 ||
        options.max_reference_relative_sigma > 1.0 || options.min_reference_depths == 0 || options.min_frame_interval == 0 ||
        (tracked_visible_fraction && (!std::isfinite(*tracked_visible_fraction) ||
         *tracked_visible_fraction < 0.0 || *tracked_visible_fraction > 1.0))) return result;
    if (frames_since_reference < options.min_frame_interval) {
        result.status = KeyframeDecisionStatus::kTooSoon;
        return result;
    }
    std::vector<double> depths;
    for (int y = 0; y < reference.depth.height; ++y) {
        for (int x = 0; x < reference.depth.width; ++x) {
            if (reference.depth.valid.at<unsigned char>(y, x) != 1) continue;
            const double rho = reference.depth.rho.at<float>(y, x);
            const double sigma = reference.depth.sigma.at<float>(y, x);
            if (std::isfinite(rho) && rho > 0.0 && std::isfinite(sigma) && sigma > 0.0 &&
                sigma / rho <= options.max_reference_relative_sigma) depths.push_back(1.0 / rho);
        }
    }
    result.usable_depths = depths.size();
    if (depths.size() < options.min_reference_depths) {
        result.status = KeyframeDecisionStatus::kInsufficientDepth;
        return result;
    }
    const auto middle = depths.begin() + depths.size() / 2;
    std::nth_element(depths.begin(), middle, depths.end());
    double median = *middle;
    if (depths.size() % 2 == 0) median = 0.5 * median + 0.5 * *std::max_element(depths.begin(), middle);
    const double world_depth = reference.scale * median;
    const double distance = (current_to_world.translation - reference_to_world.translation).stableNorm();
    const double angle = Eigen::AngleAxisd(reference_to_world.rotation.transpose() * current_to_world.rotation).angle();
    if (!std::isfinite(world_depth) || world_depth <= 0.0 || !std::isfinite(distance) || !std::isfinite(angle)) return result;
    result.median_local_depth = median;
    result.translation_ratio = distance / world_depth;
    result.rotation_degrees = angle * (180.0 / 3.14159265358979323846);
    if (!std::isfinite(result.translation_ratio)) return result;
    result.translation_trigger = result.translation_ratio > options.translation_ratio;
    result.rotation_trigger = result.rotation_degrees > options.rotation_degrees;
    result.coverage_trigger = tracked_visible_fraction && *tracked_visible_fraction < options.min_tracked_visible_fraction;
    result.status = result.translation_trigger || result.rotation_trigger || result.coverage_trigger
                        ? KeyframeDecisionStatus::kCreate : KeyframeDecisionStatus::kKeepReference;
    return result;
}

KeyframeCreationResult createPropagatedKeyframe(
    const Frame& frame, const Sim3& current_to_world, const Keyframe& reference,
    const CameraIntrinsics& camera_reference, const CameraIntrinsics& camera_current,
    const KeyframeCreationOptions& options) {
    KeyframeCreationResult result;
    const Sim3 reference_to_world = sim3FromSE3(reference.T_wc, reference.scale);
    if (!mapping_detail::validTransform(reference_to_world) || !mapping_detail::validTransform(current_to_world) ||
        !mapping_detail::validCamera(camera_reference) || !mapping_detail::validCamera(camera_current) ||
        !std::isfinite(frame.timestamp) || !std::isfinite(reference.timestamp) || frame.timestamp <= reference.timestamp ||
        frame.gray.empty() || frame.gray.type() != CV_8UC1 ||
        frame.gray.cols != camera_current.width || frame.gray.rows != camera_current.height ||
        options.pyramid_levels < 1 || options.pyramid_levels > 8 || options.min_converged_depths == 0) return result;
    const int minimum_size = 1 << (options.pyramid_levels - 1);
    if (frame.gray.cols < minimum_size || frame.gray.rows < minimum_size) return result;
    auto propagated = propagateDepth(reference.depth, camera_reference, camera_current,
                                      relativeSim3(reference_to_world, current_to_world), options.propagation);
    result.propagation_stats = propagated.stats;
    if (propagated.status != DepthPropagationStatus::kSuccess) {
        result.status = KeyframeCreationStatus::kPropagationFailed;
        return result;
    }
    const int converged = cv::countNonZero(propagated.depth.valid == 1);
    if (static_cast<std::size_t>(converged) < options.min_converged_depths) {
        result.status = KeyframeCreationStatus::kInsufficientDepth;
        return result;
    }
    auto keyframe = std::make_shared<Keyframe>();
    keyframe->timestamp = frame.timestamp;
    keyframe->T_wc = se3FromSim3(current_to_world);
    keyframe->scale = current_to_world.scale;
    keyframe->pyramid.push_back(frame.gray.clone());
    for (int level = 1; level < options.pyramid_levels; ++level) {
        cv::Mat image;
        cv::pyrDown(keyframe->pyramid.back(), image);
        keyframe->pyramid.push_back(std::move(image));
    }
    keyframe->depth = std::move(propagated.depth);
    result.source_pixels = std::move(propagated.source_pixels);
    result.keyframe = std::move(keyframe);
    result.status = KeyframeCreationStatus::kSuccess;
    return result;
}

}  // namespace sdslam
