#pragma once

#include "sdslam/core/types.h"
#include <cmath>

namespace sdslam::frontend_detail {

// 去畸变图像的归一化视线，最后一维为 1。
struct RayPair {
    Eigen::Vector3d reference, current;
};

// 极线 n = t × Ra，残差为当前像素至极线的有符号距离，分母消去平移尺度。
// 左扰动下 dn = dv × Ra + dw × n，必须同时对距离的分母求导。
// 零基线或极点上没有有效极线，此时不提供观测。
inline bool epipolarResidual(const SE3& cr, const RayPair& pair, double fx, double fy,
                             double& residual, Eigen::Matrix<double,6,1>& jacobian) {
    const Eigen::Vector3d a = cr.linear() * pair.reference;
    const Eigen::Vector3d n = cr.translation().cross(a);
    const Eigen::Vector3d m(n.x()/(fx*fx), n.y()/(fy*fy), 0);
    const double d2 = m.dot(n);
    if (!(d2 > 1e-20)) return false;
    const double d = std::sqrt(d2);
    residual = pair.current.dot(n)/d;
    const Eigen::Vector3d g = pair.current/d - m*(residual/d2);
    jacobian << a.cross(g), n.cross(g);
    return std::isfinite(residual) && jacobian.allFinite();
}

}  // namespace sdslam::frontend_detail
