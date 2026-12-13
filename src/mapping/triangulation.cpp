#include "sdslam/mapping/triangulation.h"

#include <algorithm>
#include <cmath>

#include <Eigen/SVD>

namespace sdslam {
namespace {

// 有效内参必须对应输入图像；拒绝原始畸变模型，避免静默混用两种 K。
bool validCamera(const CameraIntrinsics& camera) {
    return camera.width > 0 && camera.height > 0 &&
           std::isfinite(camera.fx) && camera.fx > 0.0 &&
           std::isfinite(camera.fy) && camera.fy > 0.0 &&
           std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
           camera.k1 == 0.0 && camera.k2 == 0.0 && camera.k3 == 0.0 &&
           camera.p1 == 0.0 && camera.p2 == 0.0;
}

// 像素坐标按连续坐标检查；patch 的额外边界由后续匹配器负责。
bool inside(const Eigen::Vector2d& pixel, const CameraIntrinsics& camera) {
    return pixel.x() >= 0.0 && pixel.y() >= 0.0 &&
           pixel.x() < camera.width && pixel.y() < camera.height;
}

// 先构造 z=1 射线；后续单位化仅用于改善线性系统条件数。
Eigen::Vector3d ray(const Eigen::Vector2d& pixel,
                    const CameraIntrinsics& camera) {
    return Eigen::Vector3d((pixel.x() - camera.cx) / camera.fx,
                           (pixel.y() - camera.cy) / camera.fy, 1.0);
}

// 调用前已验证正深度；此处直接使用有效针孔内参。
Eigen::Vector2d project(const Eigen::Vector3d& point,
                        const CameraIntrinsics& camera) {
    return Eigen::Vector2d(camera.fx * point.x() / point.z() + camera.cx,
                           camera.fy * point.y() / point.z() + camera.cy);
}

// 失败结果不携带半成品深度，防止误写入 DepthMap。
TriangulationResult failure(TriangulationStatus status) {
    TriangulationResult result;
    result.status = status;
    return result;
}

}  // namespace

TriangulationResult triangulate(
    const Eigen::Vector2d& pixel_reference,
    const Eigen::Vector2d& pixel_current,
    const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_current,
    const Sim3& reference_to_current,
    const TriangulationOptions& options) {
    const Sim3& transform = reference_to_current;
    if (!validCamera(camera_reference) || !validCamera(camera_current) ||
        !pixel_reference.allFinite() || !pixel_current.allFinite() ||
        !transform.rotation.allFinite() || !transform.translation.allFinite() ||
        !std::isfinite(transform.scale) || transform.scale <= 0.0 ||
        !std::isfinite(options.min_baseline) || options.min_baseline <= 0.0 ||
        !std::isfinite(options.min_depth) || options.min_depth <= 0.0 ||
        !std::isfinite(options.min_parallax_radians) ||
        options.min_parallax_radians <= 0.0 ||
        options.min_parallax_radians >= 1.5707963267948966 ||
        !std::isfinite(options.max_reprojection_error_pixels) ||
        options.max_reprojection_error_pixels < 0.0 ||
        (transform.rotation.transpose() * transform.rotation -
         Eigen::Matrix3d::Identity()).norm() > 1e-8 ||
        std::abs(transform.rotation.determinant() - 1.0) > 1e-8) {
        return failure(TriangulationStatus::kInvalidInput);
    }
    if (!inside(pixel_reference, camera_reference) ||
        !inside(pixel_current, camera_current)) {
        return failure(TriangulationStatus::kOutOfBounds);
    }
    if (transform.translation.stableNorm() < options.min_baseline) {
        return failure(TriangulationStatus::kInsufficientBaseline);
    }

    Eigen::Vector3d reference_ray = ray(pixel_reference, camera_reference);
    Eigen::Vector3d current_ray = ray(pixel_current, camera_current);
    if (!reference_ray.allFinite() || !current_ray.allFinite()) {
        return failure(TriangulationStatus::kNumericalFailure);
    }
    reference_ray /= reference_ray.stableNorm();
    current_ray /= current_ray.stableNorm();
    const Eigen::Vector3d rotated_ray = transform.rotation * reference_ray;
    // 平行和反平行射线均退化；atan2 在接近零视差时比 acos 更稳定。
    const double parallax = std::atan2(rotated_ray.cross(current_ray).norm(),
                                      std::abs(rotated_ray.dot(current_ray)));
    if (parallax < options.min_parallax_radians) {
        return failure(TriangulationStatus::kInsufficientParallax);
    }

    // [R f_r, -f_c] [s * range_r, range_c]^T = -t。
    // 把尺度留在未知量中，避免两列因 Sim(3) 尺度不同而失衡。
    Eigen::Matrix<double, 3, 2> matrix;
    matrix.col(0) = rotated_ray;
    matrix.col(1) = -current_ray;
    const Eigen::JacobiSVD<Eigen::Matrix<double, 3, 2>> svd(
        matrix, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.singularValues()[1] <= 1e-12 * svd.singularValues()[0]) {
        return failure(TriangulationStatus::kInsufficientParallax);
    }
    const Eigen::Vector2d ranges = svd.solve(-transform.translation);
    if (!ranges.allFinite()) {
        return failure(TriangulationStatus::kNumericalFailure);
    }
    if (ranges[0] <= 0.0 || ranges[1] <= 0.0) {
        return failure(TriangulationStatus::kBehindCamera);
    }

    // 在当前局部系取两条最近射线点的中点，并反变换到参考局部系。
    // 对两帧都检查重投影，而不是只检查某一条射线上的点。
    const Eigen::Vector3d point_current =
        0.5 * (ranges[0] * rotated_ray + transform.translation) +
        0.5 * ranges[1] * current_ray;
    const Eigen::Vector3d point_reference =
        transform.rotation.transpose() * (point_current - transform.translation) /
        transform.scale;
    if (!point_current.allFinite() || !point_reference.allFinite()) {
        return failure(TriangulationStatus::kNumericalFailure);
    }
    if (point_current.z() <= options.min_depth ||
        point_reference.z() <= options.min_depth) {
        return failure(TriangulationStatus::kBehindCamera);
    }
    const double error_reference =
        (project(point_reference, camera_reference) - pixel_reference).norm();
    const double error_current =
        (project(point_current, camera_current) - pixel_current).norm();
    if (!std::isfinite(error_reference) || !std::isfinite(error_current) ||
        !std::isfinite(1.0 / point_reference.z())) {
        return failure(TriangulationStatus::kNumericalFailure);
    }
    const double error = std::max(error_reference, error_current);
    if (error > options.max_reprojection_error_pixels) {
        return failure(TriangulationStatus::kReprojectionError);
    }
    TriangulationResult result;
    result.status = TriangulationStatus::kSuccess;
    result.point_reference = point_reference;
    result.point_current = point_current;
    result.depth_reference = point_reference.z();
    result.depth_current = point_current.z();
    result.rho_reference = 1.0 / point_reference.z();
    result.parallax_radians = parallax;
    result.reprojection_error_pixels = error;
    return result;
}

}  // namespace sdslam
