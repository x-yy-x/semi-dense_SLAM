#pragma once
#include <filesystem>
#include "sdslam/core/geometry.h"

namespace sdslam {
struct PosedImage {
    double timestamp = 0.0;
    std::filesystem::path image;
    Sim3 camera_to_world;
};
struct PoseSequence {
    std::vector<PosedImage> frames;
    std::size_t image_count = 0, unmatched_images = 0;
};
// TUM rgb.txt 与 timestamp tx ty tz qx qy qz qw 位姿；严格检查单调时间戳。
// 时间对齐使用相邻位姿的线性平移和四元数 slerp，不外推。
// 两端与图像时间的距离均不得超过 max_time_difference 秒。
PoseSequence loadPoseSequence(const std::filesystem::path& image_index,
                              const std::filesystem::path& pose_file,
                              double max_time_difference = 0.02);
}  // namespace sdslam
