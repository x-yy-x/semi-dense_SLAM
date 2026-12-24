#pragma once

#include <filesystem>
#include "sdslam/core/camera.h"
#include "sdslam/core/geometry.h"

namespace sdslam {

struct CloudPoint {
    Eigen::Vector3d world = Eigen::Vector3d::Zero();
    cv::Vec3b rgb{0, 0, 0};
    int keyframe_id = -1;
};

enum class CloudColorMode { kGray, kDepth, kInverseDepth };
struct CloudColorOptions {
    CloudColorMode mode = CloudColorMode::kGray;
    // 深度颜色使用 scale / rho，单位与世界平移一致；不是世界 Z 或观察相机 Z。
    double min_depth = 0.2, max_depth = 20.0;
    // 逆深度颜色使用局部 rho，适合与原图叠加显示。
    double min_inverse_depth = 0.05, max_inverse_depth = 5.0;
    // 仅展示使用。要求同一关键帧附近有另一收敛点支持，默认关闭以保留原始 PLY。
    bool require_neighbor = false;
};

// 只提取 valid=1；每次调用读取最新位姿并使用 transformToWorld。
// 同一个地图内所有关键帧使用此 rectified_camera；多相机需逐帧调用。
// 返回值是快照，后端修正后必须重建。调用方负责同步共享关键帧读写。
std::vector<CloudPoint> extractPointCloud(const std::vector<KeyframePtr>& keyframes,
                                        const CameraIntrinsics& rectified_camera,
                                        double max_relative_sigma = 0.25,
                                        const CloudColorOptions& color = {});
void writePly(const std::filesystem::path& path, const std::vector<CloudPoint>& points);

// 固定光轴深度区间着色：无效黑色、未收敛灰色、已收敛使用 TURBO 色图。
cv::Mat colorizeDepth(const DepthMap& depth, double min_depth, double max_depth);

// 软件 z-buffer 透视渲染。view_to_world 同样是世界<-观察相机。
cv::Mat renderPointCloud(const std::vector<CloudPoint>& points,
                         const CameraIntrinsics& view_camera, const Sim3& view_to_world,
                         int point_radius = 0);
// 自动缩放的世界 X-Z 轨迹俯视图，每次读取当前关键帧位姿。
cv::Mat renderTrajectory(const std::vector<KeyframePtr>& keyframes, int width = 640, int height = 480);

}  // namespace sdslam
