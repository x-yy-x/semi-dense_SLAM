#pragma once

#include <memory>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

namespace sdslam {

// 相机坐标系到世界坐标系的刚体变换，约定 T_wc 把相机系点变换到世界系：
// p_w = T_wc * p_c。跟踪输出、关键帧位姿统一使用该约定。
using SE3 = Eigen::Isometry3d;

// 单帧输入。图像已去畸变，跟踪与建图不再重复处理畸变。
struct Frame {
    double timestamp = 0.0;
    cv::Mat gray;
    SE3 T_wc = SE3::Identity();
};

// 关键帧的半稠密逆深度地图。rho = 1 / depth，sigma 为逆深度标准差。
// valid 语义：0 无效，1 已收敛，2 未收敛。
struct DepthMap {
    int width = 0;
    int height = 0;
    cv::Mat rho;    // CV_32F
    cv::Mat sigma;  // CV_32F
    cv::Mat valid;  // CV_8U

    bool empty() const { return rho.empty(); }
};

// 关键帧同时保存图像金字塔、深度图与 ORB 描述子。
// 描述子只为可选的回环检索预留，基本流程不依赖。
struct Keyframe {
    int id = -1;
    double timestamp = 0.0;
    SE3 T_wc = SE3::Identity();
    // 单目 Sim(3) 尺度；世界坐标 = scale * R * p_c + t。
    double scale = 1.0;
    std::vector<cv::Mat> pyramid;
    DepthMap depth;
    std::vector<cv::KeyPoint> orb_kps;
    cv::Mat orb_desc;

    // 相机系点变换到世界系，供建图、回环与可视化统一使用。
    Eigen::Vector3d transformToWorld(const Eigen::Vector3d& p_c) const {
        return scale * (T_wc.linear() * p_c) + T_wc.translation();
    }
};

using KeyframePtr = std::shared_ptr<Keyframe>;

// 单帧跟踪的统计量，用于状态机判断是否跟丢。
struct TrackStats {
    int n_pixels = 0;
    double mean_residual = 0.0;
    double inlier_ratio = 0.0;
    // 纯旋转回退可以维护姿态，但没有新平移观测，禁止融合深度。
    bool rotation_only = false;
};

}  // namespace sdslam
