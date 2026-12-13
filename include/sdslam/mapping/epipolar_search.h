#pragma once

#include "sdslam/mapping/triangulation.h"

namespace sdslam {

enum class EpipolarSearchStatus {
    kSuccess,
    kInvalidInput,
    kOutOfBounds,
    kInsufficientBaseline,
    kNoVisibleInterval,
    kInsufficientSearchLength,
    kSearchLimitExceeded,
    kLowTexture,
    kNoMatch,
    kAmbiguousMatch,
    kBoundaryMatch,
    kGeometryRejected,
};

struct EpipolarSearchOptions {
    int zncc_window = 5;                    // 奇数，范围 [3, 31]。
    double sample_step_pixels = 0.7;       // 最大采样步长，范围 (0, 1]。
    double max_search_length_pixels = 100.0;
    int max_samples = 512;                 // 含两端点，限制每次搜索开销。
    double min_patch_stddev = 3.0;         // 灰度标准差，输入强度范围 [0, 255]。
    double min_directional_gradient = 1.0; // 沿极线的 patch 梯度 RMS。
    double min_zncc = 0.85;
    double min_score_margin = 0.05;        // 最佳与非邻近次优候选的差。
    double uniqueness_radius_pixels = 2.0;
    TriangulationOptions geometry;
};

struct EpipolarSearchResult {
    EpipolarSearchStatus status = EpipolarSearchStatus::kInvalidInput;
    // 诊断字段在失败时也可读取；-2 表示尚无有效 ZNCC 分数。
    int samples = 0;
    double best_zncc = -2.0;
    double second_zncc = -2.0;
    // 仅 kSuccess 时有效；三角化失败时可读取 geometry.status。
    Eigen::Vector2d pixel_current = Eigen::Vector2d::Zero();
    TriangulationResult geometry;
};

// 输入：CV_8UC1 的已去畸变图像、对应有效 K、参考像素与参考局部 rho 区间。
// 变换方向 p_current = scale * R * p_reference + t，rho = 1/Z。
// 输出：极线上的亚像素 ZNCC 匹配及三角化结果，不修改图像或公共深度图。
// 当前使用平移对齐 patch，适合局部形变较小的相邻帧；不包含仿射 patch
// 变形、遮挡判定、像素/位姿不确定度估计。匹配成功不代表深度已收敛。
EpipolarSearchResult searchEpipolar(
    const cv::Mat& image_reference, const cv::Mat& image_current,
    const Eigen::Vector2d& pixel_reference,
    const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_current,
    const Sim3& reference_to_current, double rho_min, double rho_max,
    const EpipolarSearchOptions& options = EpipolarSearchOptions{});

}  // namespace sdslam
