#include "sdslam/mapping/depth_propagation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "depth_map_validation.h"
#include "geometry_validation.h"

namespace sdslam {
namespace {

// 所有标准差、阈值均为显式配置；非有限值不能进入投影或排序。
bool validOptions(const DepthPropagationOptions& options) {
    return std::isfinite(options.min_depth) && options.min_depth > 0.0 &&
           std::isfinite(options.min_sigma) && options.min_sigma > 0.0 &&
           std::isfinite(options.process_sigma) && options.process_sigma >= 0.0 &&
           std::isfinite(options.convergence_sigma) && options.convergence_sigma >= options.min_sigma &&
           std::isfinite(options.max_relative_sigma) && options.max_relative_sigma > 0.0 &&
           options.max_relative_sigma <= 1.0 &&
           std::isfinite(options.support_sigmas) && options.support_sigmas >= 1.0 &&
           std::isfinite(options.max_linearization_error) && options.max_linearization_error > 0.0 &&
           options.max_linearization_error <= 1.0 &&
           std::isfinite(options.compatibility_sigmas) && options.compatibility_sigmas > 0.0 &&
           std::isfinite(options.max_surface_relative_difference) &&
           options.max_surface_relative_difference > 0.0 && options.max_surface_relative_difference <= 1.0;
}

// 公共参数已校验；批量传播避免每个像素重复检查旋转正交性。
ProjectedDepth projectUnchecked(
    const Eigen::Vector2d& pixel, double rho, double sigma, unsigned char valid,
    const CameraIntrinsics& source, const CameraIntrinsics& target,
    const Sim3& transform, const DepthPropagationOptions& options) {
    ProjectedDepth result;
    if (!pixel.allFinite() || !std::isfinite(rho) || rho <= 0.0 ||
        !std::isfinite(sigma) || sigma <= 0.0 || (valid != 1 && valid != 2)) return result;
    if (pixel.x() < 0.0 || pixel.y() < 0.0 || pixel.x() > source.width - 1.0 ||
        pixel.y() > source.height - 1.0) {
        result.status = DepthPropagationStatus::kOutOfBounds;
        return result;
    }
    const double lower = rho - options.support_sigmas * sigma;
    const double upper = rho + options.support_sigmas * sigma;
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower <= 0.0) {
        result.status = DepthPropagationStatus::kUncertain;
        return result;
    }
    const Eigen::Vector3d ray((pixel.x() - source.cx) / source.fx,
                              (pixel.y() - source.cy) / source.fy, 1.0);
    const Eigen::Vector3d a = transform.scale * transform.rotation * ray;
    const Eigen::Vector3d point = a / rho + transform.translation;
    if (!a.allFinite() || !point.allFinite()) {
        result.status = DepthPropagationStatus::kNumericalFailure;
        return result;
    }
    if (point.z() <= options.min_depth) {
        result.status = DepthPropagationStatus::kBehindCamera;
        return result;
    }
    // rho_t = rho_r / (A + t_z*rho_r)，A = (s*R*q)_z。
    const double denominator = a.z() + transform.translation.z() * rho;
    if (!std::isfinite(denominator) || denominator <= 0.0) {
        result.status = DepthPropagationStatus::kNumericalFailure;
        return result;
    }
    const double propagated_rho = 1.0 / point.z();
    const double jacobian = (a.z() / denominator) / denominator;
    const double linear_sigma = std::abs(jacobian) * sigma;
    const double propagated_sigma = std::max(options.min_sigma,
                                             std::hypot(linear_sigma, options.process_sigma));
    if (!std::isfinite(propagated_rho) || propagated_rho <= 0.0 ||
        !std::isfinite(jacobian) || !std::isfinite(propagated_sigma)) {
        result.status = DepthPropagationStatus::kNumericalFailure;
        return result;
    }
    // 拒绝置信区间跨越相机平面或明显非线性的情况，不能把线性化小 sigma 当真值。
    for (double endpoint : {lower, upper}) {
        const double d = a.z() + transform.translation.z() * endpoint;
        const double target_depth = d / endpoint;
        if (!std::isfinite(d) || !std::isfinite(target_depth) || target_depth <= options.min_depth) {
            result.status = DepthPropagationStatus::kUncertain;
            return result;
        }
        const double exact = endpoint / d;
        const double linear = propagated_rho + jacobian * (endpoint - rho);
        const double tolerance = options.max_linearization_error *
                                 std::max(options.support_sigmas * linear_sigma, options.min_sigma);
        if (!std::isfinite(exact) || !std::isfinite(linear) || std::abs(exact - linear) > tolerance) {
            result.status = DepthPropagationStatus::kUncertain;
            return result;
        }
    }
    if (propagated_sigma / propagated_rho > options.max_relative_sigma) {
        result.status = DepthPropagationStatus::kUncertain;
        return result;
    }
    const Eigen::Vector2d uv(target.fx * point.x() / point.z() + target.cx,
                              target.fy * point.y() / point.z() + target.cy);
    if (!uv.allFinite() || uv.x() < 0.0 || uv.y() < 0.0 ||
        uv.x() > target.width - 1.0 || uv.y() > target.height - 1.0) {
        result.status = DepthPropagationStatus::kOutOfBounds;
        return result;
    }
    result.status = DepthPropagationStatus::kSuccess;
    result.pixel = uv;
    result.rho = propagated_rho;
    result.sigma = propagated_sigma;
    result.valid = valid == 1 && propagated_sigma <= options.convergence_sigma ? 1 : 2;
    return result;
}

struct Candidate {
    int x;
    int y;
    int source_x;
    int source_y;
    ProjectedDepth depth;
};

}  // namespace

ProjectedDepth projectDepth(
    const Eigen::Vector2d& pixel_reference, double rho, double sigma, unsigned char valid,
    const CameraIntrinsics& camera_reference, const CameraIntrinsics& camera_target,
    const Sim3& reference_to_target, const DepthPropagationOptions& options) {
    if (!mapping_detail::validCamera(camera_reference) || !mapping_detail::validCamera(camera_target) ||
        !mapping_detail::validTransform(reference_to_target) || !validOptions(options)) return {};
    return projectUnchecked(pixel_reference, rho, sigma, valid, camera_reference,
                            camera_target, reference_to_target, options);
}

DepthPropagationResult propagateDepth(
    const DepthMap& reference, const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_target, const Sim3& reference_to_target,
    const DepthPropagationOptions& options) {
    DepthPropagationResult result;
    if (!mapping_detail::validDepthLayout(reference) ||
        !mapping_detail::validCamera(camera_reference) || !mapping_detail::validCamera(camera_target) ||
        !mapping_detail::validTransform(reference_to_target) || !validOptions(options) ||
        reference.width != camera_reference.width || reference.height != camera_reference.height) return result;
    result.depth.width = camera_target.width;
    result.depth.height = camera_target.height;
    result.depth.rho = cv::Mat::zeros(camera_target.height, camera_target.width, CV_32F);
    result.depth.sigma = cv::Mat::zeros(camera_target.height, camera_target.width, CV_32F);
    result.depth.valid = cv::Mat::zeros(camera_target.height, camera_target.width, CV_8U);
    result.source_pixels = cv::Mat(camera_target.height, camera_target.width, CV_32SC2, cv::Scalar(-1, -1));
    std::vector<Candidate> candidates;
    for (int y = 0; y < reference.height; ++y) {
        for (int x = 0; x < reference.width; ++x) {
            const unsigned char valid = reference.valid.at<unsigned char>(y, x);
            if (valid == 0) continue;
            ++result.stats.input_candidates;
            const auto projected = projectUnchecked(Eigen::Vector2d(x, y),
                reference.rho.at<float>(y, x), reference.sigma.at<float>(y, x), valid,
                camera_reference, camera_target, reference_to_target, options);
            if (projected.status == DepthPropagationStatus::kBehindCamera ||
                projected.status == DepthPropagationStatus::kOutOfBounds) {
                ++result.stats.out_of_view;
                continue;
            }
            // DepthMap 使用 float，必须在窄化前验证可表示性。
            const double float_max = std::numeric_limits<float>::max();
            if (projected.status != DepthPropagationStatus::kSuccess ||
                projected.rho > float_max || projected.sigma > float_max ||
                static_cast<float>(projected.rho) <= 0.0f || static_cast<float>(projected.sigma) <= 0.0f) {
                ++result.stats.rejected;
                continue;
            }
            candidates.push_back(Candidate{static_cast<int>(std::floor(projected.pixel.x() + 0.5)),
                static_cast<int>(std::floor(projected.pixel.y() + 0.5)), x, y, projected});
        }
    }
    result.stats.projected = candidates.size();
    // 以目标像素分组，近表面在前；固定 tie-break 使结果不依赖候选遍历顺序。
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.y != b.y) return a.y < b.y;
        if (a.x != b.x) return a.x < b.x;
        if (a.depth.rho != b.depth.rho) return a.depth.rho > b.depth.rho;
        if (a.source_y != b.source_y) return a.source_y < b.source_y;
        return a.source_x < b.source_x;
    });
    for (std::size_t begin = 0; begin < candidates.size();) {
        std::size_t end = begin + 1;
        const auto& nearest = candidates[begin];
        const Candidate* best = &nearest;
        while (end < candidates.size() && candidates[end].x == nearest.x && candidates[end].y == nearest.y) {
            const auto& candidate = candidates[end];
            const double difference = nearest.depth.rho - candidate.depth.rho;
            const double statistical_limit = options.compatibility_sigmas *
                std::hypot(nearest.depth.sigma, candidate.depth.sigma);
            if (difference > statistical_limit ||
                difference / nearest.depth.rho > options.max_surface_relative_difference) {
                ++result.stats.occluded;
            } else {
                ++result.stats.compatible_collisions;
                if (candidate.depth.sigma < best->depth.sigma ||
                    (candidate.depth.sigma == best->depth.sigma && candidate.depth.valid < best->depth.valid)) {
                    best = &candidate;
                }
            }
            ++end;
        }
        result.depth.rho.at<float>(nearest.y, nearest.x) = static_cast<float>(best->depth.rho);
        result.depth.sigma.at<float>(nearest.y, nearest.x) = static_cast<float>(best->depth.sigma);
        result.depth.valid.at<unsigned char>(nearest.y, nearest.x) = best->depth.valid;
        result.source_pixels.at<cv::Vec2i>(nearest.y, nearest.x) = cv::Vec2i(best->source_x, best->source_y);
        ++result.stats.output_pixels;
        begin = end;
    }
    result.status = DepthPropagationStatus::kSuccess;
    return result;
}

}  // namespace sdslam
