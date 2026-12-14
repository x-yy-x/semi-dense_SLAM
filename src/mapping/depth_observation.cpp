#include "sdslam/mapping/depth_observation.h"

#include <algorithm>
#include <cmath>

namespace sdslam {

DepthObservation estimateDepthObservation(
    const Eigen::Vector2d& pixel_reference,
    const Eigen::Vector2d& pixel_current,
    const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_current,
    const Sim3& reference_to_current,
    const DepthObservationOptions& options) {
    DepthObservation result;
    if (!std::isfinite(options.sigma_pixel) || options.sigma_pixel <= 0.0 ||
        !std::isfinite(options.min_sigma_rho) || options.min_sigma_rho <= 0.0 ||
        !std::isfinite(options.max_relative_sigma) || options.max_relative_sigma <= 0.0 ||
        options.max_relative_sigma > 1.0 ||
        !std::isfinite(options.max_linearization_error) || options.max_linearization_error <= 0.0 ||
        options.max_linearization_error > 1.0) {
        return result;
    }
    const auto center = triangulate(pixel_reference, pixel_current, camera_reference,
                                     camera_current, reference_to_current, options.geometry);
    result.geometry_status = center.status;
    if (center.status != TriangulationStatus::kSuccess) {
        result.status = center.status == TriangulationStatus::kInvalidInput
                            ? DepthObservationStatus::kInvalidInput
                            : DepthObservationStatus::kGeometryRejected;
        return result;
    }

    const Eigen::Vector3d ray((pixel_reference.x() - camera_reference.cx) / camera_reference.fx,
                              (pixel_reference.y() - camera_reference.cy) / camera_reference.fy, 1.0);
    const Eigen::Vector3d a = reference_to_current.scale * reference_to_current.rotation * ray;
    const Eigen::Vector3d b = reference_to_current.translation;
    const Eigen::Vector3d h = a + b * center.rho_reference;
    if (!h.allFinite() || h.z() <= 0.0) {
        result.status = DepthObservationStatus::kUnobservable;
        return result;
    }
    // u(rho)=fx*(a_x+b_x*rho)/(a_z+b_z*rho)+cx，v 同理。
    // 使用归一化商的导数，避免显式构造大数 h_z^2。
    const Eigen::Vector2d jacobian(
        camera_current.fx * (b.x() - h.x() / h.z() * b.z()) / h.z(),
        camera_current.fy * (b.y() - h.y() / h.z() * b.z()) / h.z());
    const double sensitivity = jacobian.stableNorm();
    if (!jacobian.allFinite() || !std::isfinite(sensitivity) || sensitivity <= 0.0) {
        result.status = DepthObservationStatus::kUnobservable;
        return result;
    }
    const double sigma = options.sigma_pixel / sensitivity;
    if (!std::isfinite(sigma) || sigma <= 0.0) {
        result.status = DepthObservationStatus::kUnobservable;
        return result;
    }
    const double published_sigma = std::max(sigma, options.min_sigma_rho);
    if (published_sigma / center.rho_reference > options.max_relative_sigma) {
        result.status = DepthObservationStatus::kNonlinearUncertainty;
        return result;
    }

    // 若一倍像素噪声已经触发出界、负深度或病态三角化，不能输出小方差。
    const Eigen::Vector2d direction = jacobian / sensitivity;
    for (double sign : {-1.0, 1.0}) {
        const auto perturbed = triangulate(pixel_reference,
            pixel_current + sign * options.sigma_pixel * direction,
            camera_reference, camera_current, reference_to_current, options.geometry);
        if (perturbed.status != TriangulationStatus::kSuccess) {
            result.status = DepthObservationStatus::kGeometryRejected;
            result.geometry_status = perturbed.status;
            return result;
        }
        const double predicted = center.rho_reference + sign * sigma;
        if (std::abs(perturbed.rho_reference - predicted) / sigma > options.max_linearization_error) {
            result.status = DepthObservationStatus::kNonlinearUncertainty;
            return result;
        }
    }
    result.status = DepthObservationStatus::kSuccess;
    result.rho = center.rho_reference;
    result.sigma = published_sigma;
    return result;
}

}  // namespace sdslam
