#include "sdslam/frontend/preprocessor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace sdslam {

PreprocessConfig loadPreprocessConfig(const std::string& path) {
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) throw std::runtime_error("无法读取前端配置: " + path);
    PreprocessConfig config;
    storage["pyramid_levels"] >> config.pyramid_levels;
    storage["max_pixels_per_level"] >> config.max_pixels_per_level;
    storage["gradient_threshold"] >> config.gradient_threshold;
    return config;
}

Preprocessor::Preprocessor(const PreprocessConfig& config) : config_(config) {
    if (config.pyramid_levels < 1 || config.pyramid_levels > 6 ||
        config.max_pixels_per_level < 1 || !std::isfinite(config.gradient_threshold) ||
        config.gradient_threshold <= 0) throw std::invalid_argument("前端预处理参数无效");
}

PreprocessedFrame Preprocessor::process(const cv::Mat& gray, const cv::Mat& rectified_K, int selection_levels) const {
    if (gray.empty() || gray.type() != CV_8UC1 ||
        std::min(gray.rows, gray.cols) < (1 << config_.pyramid_levels) ||
        rectified_K.rows != 3 || rectified_K.cols != 3 || rectified_K.channels() != 1) {
        throw std::invalid_argument("预处理需要足够大的灰度图和 3x3 内参");
    }
    PreprocessedFrame result;
    cv::Mat base;
    cv::GaussianBlur(gray, base, cv::Size(5, 5), 1.0);
    result.pyramid.push_back(base);
    cv::Mat K;
    rectified_K.convertTo(K, CV_64F);
    result.intrinsics.push_back(K);
    for (int level = 1; level < config_.pyramid_levels; ++level) {
        cv::Mat image;
        cv::pyrDown(result.pyramid.back(), image);
        result.pyramid.push_back(image);
        K = K.clone();
        K.row(0) *= 0.5; K.row(1) *= 0.5;
        result.intrinsics.push_back(K);
    }
    for (const auto& image : result.pyramid) {
        if (static_cast<int>(result.pixels.size()) >= selection_levels) {
            result.pixels.emplace_back();
            continue;
        }
        cv::Mat gx, gy, magnitude;
        cv::Sobel(image, gx, CV_32F, 1, 0, 3, 0.125);
        cv::Sobel(image, gy, CV_32F, 0, 1, 3, 0.125);
        cv::magnitude(gx, gy, magnitude);
        // 将梯度方向量化至 8 邻域，沿梯度方向进行非极大值抑制。
        std::vector<std::vector<cv::Point>> cells(48);
        for (int y = 2; y < image.rows - 2; ++y) {
            for (int x = 2; x < image.cols - 2; ++x) {
                const float strength = magnitude.at<float>(y, x);
                if (strength < config_.gradient_threshold) continue;
                const float vx = gx.at<float>(y, x), vy = gy.at<float>(y, x);
                const float ax = std::abs(vx), ay = std::abs(vy);
                const int dx = ax < 0.41421356f * ay ? 0 : (vx >= 0 ? 1 : -1);
                const int dy = ay < 0.41421356f * ax ? 0 : (vy >= 0 ? 1 : -1);
                if (strength >= magnitude.at<float>(y + dy, x + dx) &&
                    strength > magnitude.at<float>(y - dy, x - dx)) {
                    cells[(y * 6 / image.rows) * 8 + x * 8 / image.cols].emplace_back(x, y);
                }
            }
        }
        const auto stronger = [&magnitude](cv::Point a, cv::Point b) {
            return magnitude.at<float>(a) > magnitude.at<float>(b);
        };
        std::vector<cv::Point> points;
        const size_t quota = (config_.max_pixels_per_level + 47) / 48;
        for (auto& cell : cells) {
            if (cell.size() > quota) {
                std::partial_sort(cell.begin(), cell.begin() + quota, cell.end(), stronger);
                cell.resize(quota);
            }
            points.insert(points.end(), cell.begin(), cell.end());
        }
        if (points.size() > static_cast<size_t>(config_.max_pixels_per_level)) {
            std::partial_sort(points.begin(), points.begin() + config_.max_pixels_per_level,
                              points.end(), stronger);
            points.resize(config_.max_pixels_per_level);
        }
        result.pixels.push_back(std::move(points));
    }
    return result;
}

}  // namespace sdslam
