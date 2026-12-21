#pragma once

#include <algorithm>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sdslam/core/types.h"

namespace sdslam {

// 反对称矩阵，用于 SO(3)/SE(3) 的指数映射。
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d matrix;
    matrix << 0.0, -v.z(), v.y(),
              v.z(), 0.0, -v.x(),
              -v.y(), v.x(), 0.0;
    return matrix;
}

// 旋转向量到旋转矩阵（Rodrigues 公式）。
inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& omega) {
    const double theta = omega.norm();
    const Eigen::Matrix3d W = skew(omega);
    if (theta < 1e-10) {
        return Eigen::Matrix3d::Identity() + W + 0.5 * W * W;
    }
    const double a = std::sin(theta) / theta;
    const double b = (1.0 - std::cos(theta)) / (theta * theta);
    return Eigen::Matrix3d::Identity() + a * W + b * W * W;
}

// 旋转矩阵到旋转向量；用 AngleAxis 处理接近 pi 的情况。
inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& rotation) {
    const Eigen::AngleAxisd angle_axis(rotation);
    return angle_axis.angle() * angle_axis.axis();
}

// SO(3) 左雅可比，把旋转向量增量映射到平移增量。
inline Eigen::Matrix3d leftJacobianSO3(const Eigen::Vector3d& omega) {
    const double theta = omega.norm();
    const Eigen::Matrix3d W = skew(omega);
    if (theta < 1e-8) {
        return Eigen::Matrix3d::Identity() + 0.5 * W + (1.0 / 6.0) * W * W;
    }
    const double a = (1.0 - std::cos(theta)) / (theta * theta);
    const double b = (theta - std::sin(theta)) / (theta * theta * theta);
    return Eigen::Matrix3d::Identity() + a * W + b * W * W;
}

inline Eigen::Matrix3d inverseLeftJacobianSO3(const Eigen::Vector3d& omega) {
    const double theta = omega.norm();
    const Eigen::Matrix3d W = skew(omega);
    if (theta < 1e-8) {
        return Eigen::Matrix3d::Identity() - 0.5 * W + (1.0 / 12.0) * W * W;
    }
    const double c = 1.0 / (theta * theta) -
                     (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta));
    return Eigen::Matrix3d::Identity() - 0.5 * W + c * W * W;
}

// 相似变换：p_world = scale * R * p_camera + t。
// 单目 SLAM 的尺度漂移用 Sim(3) 表示，回环与位姿图统一使用该类型。
struct Sim3 {
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    double scale = 1.0;

    static Sim3 Identity() { return Sim3(); }

    Eigen::Vector3d transform(const Eigen::Vector3d& point) const {
        return scale * (rotation * point) + translation;
    }

    Sim3 inverse() const {
        Sim3 result;
        result.rotation = rotation.transpose();
        result.translation = -(1.0 / scale) * (rotation.transpose() * translation);
        result.scale = 1.0 / scale;
        return result;
    }

    // 组合：先应用 rhs，再应用 *this。
    Sim3 operator*(const Sim3& rhs) const {
        Sim3 result;
        result.rotation = rotation * rhs.rotation;
        result.translation = scale * (rotation * rhs.translation) + translation;
        result.scale = scale * rhs.scale;
        return result;
    }

    // 指数映射：xi = [rho(3), omega(3), sigma(1)]。
    static Sim3 exp(const Eigen::Matrix<double, 7, 1>& xi) {
        Sim3 result;
        const Eigen::Vector3d rho = xi.head<3>();
        const Eigen::Vector3d omega = xi.segment<3>(3);
        result.rotation = expSO3(omega);
        result.translation = leftJacobianSO3(omega) * rho;
        result.scale = std::exp(xi[6]);
        return result;
    }

    Eigen::Matrix<double, 7, 1> log() const {
        Eigen::Matrix<double, 7, 1> xi;
        const Eigen::Vector3d omega = logSO3(rotation);
        xi.head<3>() = inverseLeftJacobianSO3(omega) * translation;
        xi.segment<3>(3) = omega;
        xi[6] = std::log(scale);
        return xi;
    }
};

// SE(3) 指数/对数，xi = [rho(3), omega(3)]，用于前端位姿更新和测试。
inline SE3 expSE3(const Eigen::Matrix<double, 6, 1>& xi) {
    SE3 pose = SE3::Identity();
    const Eigen::Vector3d rho = xi.head<3>();
    const Eigen::Vector3d omega = xi.tail<3>();
    pose.linear() = expSO3(omega);
    pose.translation() = leftJacobianSO3(omega) * rho;
    return pose;
}

inline Eigen::Matrix<double, 6, 1> logSE3(const SE3& pose) {
    Eigen::Matrix<double, 6, 1> xi;
    const Eigen::Vector3d omega = logSO3(pose.linear());
    xi.head<3>() = inverseLeftJacobianSO3(omega) * pose.translation();
    xi.tail<3>() = omega;
    return xi;
}

// 两个 Sim(3) 之间的相对变换：把 from 相机系的点变换到 to 相机系。
inline Sim3 relativeSim3(const Sim3& from_wc, const Sim3& to_wc) {
    return to_wc.inverse() * from_wc;
}

inline Sim3 sim3FromSE3(const SE3& pose, double scale = 1.0) {
    Sim3 result;
    result.rotation = pose.linear();
    result.translation = pose.translation();
    result.scale = scale;
    return result;
}

inline SE3 se3FromSim3(const Sim3& pose) {
    SE3 result = SE3::Identity();
    result.linear() = pose.rotation;
    result.translation() = pose.translation;
    return result;
}

}  // namespace sdslam
