#include "sdslam/mapping/epipolar_search.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "geometry_validation.h"

namespace sdslam {
namespace {

// 原始畸变内参不能用于已去畸变图像；尺寸也必须与图像一致。
bool validImage(const cv::Mat& image, const CameraIntrinsics& camera, int window) {
    return !image.empty() && image.type() == CV_8UC1 &&
           image.cols == camera.width && image.rows == camera.height &&
           image.cols >= window + 2 && image.rows >= window + 2 &&
           mapping_detail::validCamera(camera);
}

// 窗口和采样上限防止非法配置导致整数溢出或无界分配。
bool validOptions(const EpipolarSearchOptions& options) {
    return options.zncc_window >= 3 && options.zncc_window <= 31 &&
           options.zncc_window % 2 == 1 &&
           std::isfinite(options.sample_step_pixels) &&
           options.sample_step_pixels > 0.0 && options.sample_step_pixels <= 1.0 &&
           std::isfinite(options.max_search_length_pixels) &&
           options.max_search_length_pixels > 0.0 &&
           options.max_samples >= 3 && options.max_samples <= 100000 &&
           std::isfinite(options.min_patch_stddev) && options.min_patch_stddev > 0.0 &&
           std::isfinite(options.min_directional_gradient) &&
           options.min_directional_gradient > 0.0 &&
           std::isfinite(options.min_zncc) && options.min_zncc >= -1.0 &&
           options.min_zncc <= 1.0 && std::isfinite(options.min_score_margin) &&
           options.min_score_margin > 0.0 && options.min_score_margin <= 2.0 &&
           std::isfinite(options.uniqueness_radius_pixels) &&
           options.uniqueness_radius_pixels >= options.sample_step_pixels;
}

// 对 rho 区间施加线性约束 a + b*rho >= 0；不先投影越过相机平面的端点。
bool clipInterval(double a, double b, double* lower, double* upper) {
    const double first = a + b * *lower;
    const double last = a + b * *upper;
    if (!std::isfinite(first) || !std::isfinite(last)) return false;
    if (first < 0.0 && last < 0.0) return false;
    if (first < 0.0) *lower = -a / b;
    if (last < 0.0) *upper = -a / b;
    return *lower <= *upper;
}

// 双线性插值；按行访问支持非连续 ROI。坐标范围由调用者事先验证。
double intensity(const cv::Mat& image, double x, double y) {
    const int ix = std::min(static_cast<int>(std::floor(x)), image.cols - 2);
    const int iy = std::min(static_cast<int>(std::floor(y)), image.rows - 2);
    const double dx = x - ix;
    const double dy = y - iy;
    const auto* top = image.ptr<unsigned char>(iy);
    const auto* bottom = image.ptr<unsigned char>(iy + 1);
    return (1.0 - dy) * ((1.0 - dx) * top[ix] + dx * top[ix + 1]) +
           dy * ((1.0 - dx) * bottom[ix] + dx * bottom[ix + 1]);
}

// 保留一像素裕量，用于匹配后沿极线计算中心差分。
bool insidePatch(const cv::Mat& image, const Eigen::Vector2d& center, int radius) {
    const double margin = radius + 1.0;
    return center.allFinite() && center.x() >= margin && center.y() >= margin &&
           center.x() <= image.cols - 1.0 - margin &&
           center.y() <= image.rows - 1.0 - margin;
}

// patch 去均值并归一化；返回 false 表示纹理能量不足。
bool normalizedPatch(const cv::Mat& image, const Eigen::Vector2d& center,
                     int radius, double min_stddev, std::vector<double>* values) {
    if (!insidePatch(image, center, radius)) return false;
    values->clear();
    double sum = 0.0;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const double value = intensity(image, center.x() + dx, center.y() + dy);
            values->push_back(value);
            sum += value;
        }
    }
    const double mean = sum / values->size();
    double squared_norm = 0.0;
    for (double& value : *values) {
        value -= mean;
        squared_norm += value * value;
    }
    if (squared_norm < min_stddev * min_stddev * values->size()) return false;
    const double norm = std::sqrt(squared_norm);
    for (double& value : *values) value /= norm;
    return true;
}

// 单趟计算候选 patch 的 ZNCC。参考向量已是零均值单位向量，因此不需要构造、
// 去均值、归一化候选向量；sum/sum²/dot 一次遍历同时累加，逐行预计算双线性权重
// 与整数像素下标，避免每个采样点重复 floor 和边界判断。与 normalizedPatch+dot
// 数值等价（阈值与 clamp 均保持一致），仅是同一搜索的更快实现。
double znccWithReference(const cv::Mat& image, const Eigen::Vector2d& center, int radius,
                         double min_stddev, const std::vector<double>& reference,
                         double reference_sum) {
    const int ix0 = static_cast<int>(std::floor(center.x()));
    const int iy0 = static_cast<int>(std::floor(center.y()));
    const double fx = center.x() - ix0;
    const double fy = center.y() - iy0;
    double sum = 0.0, sum_sq = 0.0, dot = 0.0;
    std::size_t k = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        const auto* top = image.ptr<unsigned char>(iy0 + dy);
        const auto* bottom = image.ptr<unsigned char>(iy0 + dy + 1);
        for (int dx = -radius; dx <= radius; ++dx) {
            const int ix = ix0 + dx;
            const double up = top[ix] + fx * (top[ix + 1] - top[ix]);
            const double down = bottom[ix] + fx * (bottom[ix + 1] - bottom[ix]);
            const double value = up + fy * (down - up);
            sum += value;
            sum_sq += value * value;
            dot += reference[k] * value;
            ++k;
        }
    }
    const double count = static_cast<double>((2 * radius + 1) * (2 * radius + 1));
    const double centered = sum_sq - sum * sum / count;
    if (centered < min_stddev * min_stddev * count) return -2.0;
    const double mean = sum / count;
    const double correlation = (dot - mean * reference_sum) / std::sqrt(centered);
    return std::clamp(correlation, -1.0, 1.0);
}

// 沿极线的纹理变化决定深度可观测性；仅总梯度大仍可能存在孔径问题。
double directionalGradient(const cv::Mat& image, const Eigen::Vector2d& center,
                           const Eigen::Vector2d& direction, int radius) {
    double sum = 0.0;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const Eigen::Vector2d point = center + Eigen::Vector2d(dx, dy);
            const double difference =
                intensity(image, point.x() + 0.5 * direction.x(),
                          point.y() + 0.5 * direction.y()) -
                intensity(image, point.x() - 0.5 * direction.x(),
                          point.y() - 0.5 * direction.y());
            sum += difference * difference;
        }
    }
    const int width = 2 * radius + 1;
    return std::sqrt(sum / (width * width));
}

}  // namespace

EpipolarSearchResult searchEpipolar(
    const cv::Mat& image_reference, const cv::Mat& image_current,
    const Eigen::Vector2d& pixel_reference,
    const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_current,
    const Sim3& reference_to_current, double rho_min, double rho_max,
    const EpipolarSearchOptions& options) {
    EpipolarSearchResult result;
    // 只写诊断状态，失败时不暴露半成品匹配点或深度。
    const auto fail = [&](EpipolarSearchStatus status) {
        result.status = status;
        return result;
    };
    if (!validOptions(options) ||
        !validImage(image_reference, camera_reference, options.zncc_window) ||
        !validImage(image_current, camera_current, options.zncc_window) ||
        !pixel_reference.allFinite() || !std::isfinite(rho_min) ||
        !std::isfinite(rho_max) || rho_min <= 0.0 || rho_min >= rho_max ||
        !mapping_detail::validTransform(reference_to_current) ||
        !mapping_detail::validGeometryOptions(options.geometry)) {
        return fail(EpipolarSearchStatus::kInvalidInput);
    }
    const int radius = options.zncc_window / 2;
    if (!insidePatch(image_reference, pixel_reference, radius)) {
        return fail(EpipolarSearchStatus::kOutOfBounds);
    }
    if (reference_to_current.translation.stableNorm() < options.geometry.min_baseline) {
        return fail(EpipolarSearchStatus::kInsufficientBaseline);
    }
    std::vector<double> reference_patch;
    if (!normalizedPatch(image_reference, pixel_reference, radius,
                         options.min_patch_stddev, &reference_patch)) {
        return fail(EpipolarSearchStatus::kLowTexture);
    }

    const Eigen::Vector3d ray((pixel_reference.x() - camera_reference.cx) / camera_reference.fx,
                              (pixel_reference.y() - camera_reference.cy) / camera_reference.fy, 1.0);
    const Eigen::Vector3d a = reference_to_current.scale * reference_to_current.rotation * ray;
    const Eigen::Vector3d b = reference_to_current.translation;
    const auto& camera = camera_current;
    // h(rho) = K_c (s R q_r + t rho)。正深度区域内，每条视口约束都是线性的。
    const Eigen::Vector3d ha(camera.fx * a.x() + camera.cx * a.z(),
                             camera.fy * a.y() + camera.cy * a.z(), a.z());
    const Eigen::Vector3d hb(camera.fx * b.x() + camera.cx * b.z(),
                             camera.fy * b.y() + camera.cy * b.z(), b.z());
    if (!ha.allFinite() || !hb.allFinite()) return fail(EpipolarSearchStatus::kInvalidInput);
    double lower = rho_min;
    double upper = rho_max;
    const double left = radius + 1.0;
    const double top = left;
    const double right = camera.width - 1.0 - left;
    const double bottom = camera.height - 1.0 - top;
    if (!clipInterval(a.z(), b.z() - options.geometry.min_depth, &lower, &upper) ||
        !clipInterval(ha.x() - left * ha.z(), hb.x() - left * hb.z(), &lower, &upper) ||
        !clipInterval(right * ha.z() - ha.x(), right * hb.z() - hb.x(), &lower, &upper) ||
        !clipInterval(ha.y() - top * ha.z(), hb.y() - top * hb.z(), &lower, &upper) ||
        !clipInterval(bottom * ha.z() - ha.y(), bottom * hb.z() - hb.y(), &lower, &upper)) {
        return fail(EpipolarSearchStatus::kNoVisibleInterval);
    }
    const Eigen::Vector3d h_start = ha + lower * hb;
    const Eigen::Vector3d h_end = ha + upper * hb;
    if (!h_start.allFinite() || !h_end.allFinite() || h_start.z() <= 0.0 || h_end.z() <= 0.0) {
        return fail(EpipolarSearchStatus::kNoVisibleInterval);
    }
    const Eigen::Vector2d start = h_start.head<2>() / h_start.z();
    const Eigen::Vector2d end = h_end.head<2>() / h_end.z();
    const double length = (end - start).norm();
    if (!std::isfinite(length)) return fail(EpipolarSearchStatus::kNoVisibleInterval);
    if (length < 2.0 * options.sample_step_pixels) {
        return fail(EpipolarSearchStatus::kInsufficientSearchLength);
    }
    const double intervals = std::ceil(length / options.sample_step_pixels);
    if (length > options.max_search_length_pixels || intervals > options.max_samples - 1) {
        return fail(EpipolarSearchStatus::kSearchLimitExceeded);
    }
    const int count = static_cast<int>(intervals) + 1;
    const double step = length / (count - 1);
    const Eigen::Vector2d direction = (end - start) / length;
    double reference_sum = 0.0;
    for (double value : reference_patch) reference_sum += value;
    const auto score = [&](const Eigen::Vector2d& pixel) {
        if (!insidePatch(image_current, pixel, radius)) return -2.0;
        return znccWithReference(image_current, pixel, radius, options.min_patch_stddev,
                                 reference_patch, reference_sum);
    };
    std::vector<double> scores(count);
    int best = 0;
    bool has_texture = false;
    for (int i = 0; i < count; ++i) {
        scores[i] = score(start + direction * (i * step));
        has_texture = has_texture || scores[i] >= -1.0;
        if (scores[i] > scores[best]) best = i;
    }
    result.samples = count;
    result.best_zncc = scores[best];
    if (!has_texture) return fail(EpipolarSearchStatus::kLowTexture);
    if (result.best_zncc < options.min_zncc) return fail(EpipolarSearchStatus::kNoMatch);
    for (int i = 0; i < count; ++i) {
        if (std::abs(i - best) * step > options.uniqueness_radius_pixels) {
            result.second_zncc = std::max(result.second_zncc, scores[i]);
        }
    }
    if (result.second_zncc >= -1.0 &&
        result.best_zncc - result.second_zncc < options.min_score_margin) {
        return fail(EpipolarSearchStatus::kAmbiguousMatch);
    }
    // 端点最大值可能意味着真实峰位于区间外，不能把截断搜索伪装成有效观测。
    if (best == 0 || best == count - 1 || scores[best - 1] < -1.0 || scores[best + 1] < -1.0) {
        return fail(EpipolarSearchStatus::kBoundaryMatch);
    }
    const double curvature = scores[best - 1] - 2.0 * scores[best] + scores[best + 1];
    if (curvature >= -1e-6) return fail(EpipolarSearchStatus::kAmbiguousMatch);
    const double offset = std::clamp(0.5 * (scores[best - 1] - scores[best + 1]) / curvature, -0.5, 0.5);
    Eigen::Vector2d matched = start + direction * ((best + offset) * step);
    const double refined_score = score(matched);
    if (refined_score >= result.best_zncc) {
        result.best_zncc = refined_score;
    } else {
        matched = start + direction * (best * step);
    }
    if (directionalGradient(image_current, matched, direction, radius) < options.min_directional_gradient) {
        return fail(EpipolarSearchStatus::kLowTexture);
    }
    const auto geometry = triangulate(pixel_reference, matched, camera_reference,
                                       camera_current, reference_to_current, options.geometry);
    if (geometry.status != TriangulationStatus::kSuccess) {
        result.geometry = geometry;
        return fail(EpipolarSearchStatus::kGeometryRejected);
    }
    if (geometry.rho_reference < rho_min || geometry.rho_reference > rho_max) {
        return fail(EpipolarSearchStatus::kGeometryRejected);
    }
    result.status = EpipolarSearchStatus::kSuccess;
    result.pixel_current = matched;
    result.geometry = geometry;
    return result;
}

}  // namespace sdslam
