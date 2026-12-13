#pragma once

#include <cmath>

#include "sdslam/mapping/triangulation.h"

namespace sdslam {
namespace mapping_detail {

// 几何模块内部共用校验：有效针孔 K 不携带原始畸变参数。
inline bool validCamera(const CameraIntrinsics& camera) {
    return camera.width > 0 && camera.height > 0 &&
           std::isfinite(camera.fx) && camera.fx > 0.0 &&
           std::isfinite(camera.fy) && camera.fy > 0.0 &&
           std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
           camera.k1 == 0.0 && camera.k2 == 0.0 && camera.k3 == 0.0 &&
           camera.p1 == 0.0 && camera.p2 == 0.0;
}

// 位姿必须是有限的正尺度 Sim(3)，不接受反射或非正交旋转。
inline bool validTransform(const Sim3& transform) {
    return transform.rotation.allFinite() && transform.translation.allFinite() &&
           std::isfinite(transform.scale) && transform.scale > 0.0 &&
           (transform.rotation.transpose() * transform.rotation -
            Eigen::Matrix3d::Identity()).norm() <= 1e-8 &&
           std::abs(transform.rotation.determinant() - 1.0) <= 1e-8;
}

// 几何门限使用局部长度、弧度和像素，拒绝非有限值及无意义的范围。
inline bool validGeometryOptions(const TriangulationOptions& options) {
    return std::isfinite(options.min_baseline) && options.min_baseline > 0.0 &&
           std::isfinite(options.min_depth) && options.min_depth > 0.0 &&
           std::isfinite(options.min_parallax_radians) &&
           options.min_parallax_radians > 0.0 &&
           options.min_parallax_radians < 1.5707963267948966 &&
           std::isfinite(options.max_reprojection_error_pixels) &&
           options.max_reprojection_error_pixels >= 0.0;
}

}  // namespace mapping_detail
}  // namespace sdslam
