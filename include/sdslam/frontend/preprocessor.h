#pragma once

#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace sdslam {

struct PreprocessConfig {
    int pyramid_levels = 4;
    int max_pixels_per_level = 3000;
    double gradient_threshold = 10.0;  // 归一化 Sobel 灰度梯度阈值
};

// 读取 frontend.yaml 中预处理参数，其余跟踪参数由后续 Tracker 使用。
PreprocessConfig loadPreprocessConfig(const std::string& path);

struct PreprocessedFrame {
    std::vector<cv::Mat> pyramid;
    std::vector<std::vector<cv::Point>> pixels;  // 各层自己的 x,y 像素坐标
    std::vector<cv::Mat> intrinsics;             // 各层去畸变后的 K
};

class Preprocessor {
public:
    // 输入配置；不修改 core 接口，供 Tracker 和独立工具共同调用。
    explicit Preprocessor(const PreprocessConfig& config = PreprocessConfig());

    // 输入 CV_8UC1 去畸变图和对应 3x3 K；输出灰度金字塔、梯度选点和每层 K。
    // selection_levels 限定需梯度选点的层数，其余层仍生成图像和内参。
    PreprocessedFrame process(const cv::Mat& gray, const cv::Mat& rectified_K, int selection_levels = 6) const;

private:
    PreprocessConfig config_;
};

}  // namespace sdslam
