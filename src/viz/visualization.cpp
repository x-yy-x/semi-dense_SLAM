#include "sdslam/viz/visualization.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace sdslam {
namespace {
bool validCamera(const CameraIntrinsics& k) {
    return k.width > 0 && k.height > 0 && std::isfinite(k.fx) && k.fx > 0 &&
        std::isfinite(k.fy) && k.fy > 0 && std::isfinite(k.cx) && std::isfinite(k.cy) &&
        k.k1 == 0 && k.k2 == 0 && k.k3 == 0 && k.p1 == 0 && k.p2 == 0;
}
bool validPose(const Sim3& p) {
    return p.rotation.allFinite() && p.translation.allFinite() && std::isfinite(p.scale) && p.scale > 0 &&
        (p.rotation.transpose() * p.rotation - Eigen::Matrix3d::Identity()).norm() < 1e-8 &&
        std::abs(p.rotation.determinant() - 1) < 1e-8;
}
bool validDepth(const DepthMap& d) {
    return d.width > 0 && d.height > 0 && d.rho.cols == d.width && d.rho.rows == d.height &&
        d.rho.type() == CV_32FC1 && d.sigma.type() == CV_32FC1 && d.valid.type() == CV_8UC1 &&
        d.rho.size() == d.sigma.size() && d.rho.size() == d.valid.size();
}
}  // namespace

std::vector<CloudPoint> extractPointCloud(const std::vector<KeyframePtr>& keyframes,
                                         const CameraIntrinsics& camera, double max_relative_sigma,
                                         const CloudColorOptions& color) {
    if (!validCamera(camera) || !std::isfinite(max_relative_sigma) || max_relative_sigma <= 0)
        throw std::invalid_argument("非法点云相机或不确定度门限");
    if (color.mode != CloudColorMode::kGray && color.mode != CloudColorMode::kDepth &&
        color.mode != CloudColorMode::kInverseDepth)
        throw std::invalid_argument("非法点云颜色模式");
    if (color.mode == CloudColorMode::kDepth &&
        (!std::isfinite(color.min_depth) || color.min_depth <= 0 ||
         !std::isfinite(color.max_depth) || color.max_depth <= color.min_depth))
        throw std::invalid_argument("非法深度颜色区间");
    if (color.mode == CloudColorMode::kInverseDepth &&
        (!std::isfinite(color.min_inverse_depth) || color.min_inverse_depth <= 0 ||
         !std::isfinite(color.max_inverse_depth) ||
         color.max_inverse_depth <= color.min_inverse_depth))
        throw std::invalid_argument("非法逆深度颜色区间");
    cv::Mat palette;
    if (color.mode == CloudColorMode::kDepth ||
        color.mode == CloudColorMode::kInverseDepth) {
        cv::Mat ramp(1, 256, CV_8U);
        for (int i = 0; i < 256; ++i) ramp.at<unsigned char>(0, i) = static_cast<unsigned char>(i);
        cv::applyColorMap(ramp, palette, cv::COLORMAP_TURBO);
    }
    std::vector<CloudPoint> points;
    for (const auto& kf : keyframes) {
        if (!kf || !validPose(sim3FromSE3(kf->T_wc, kf->scale)) || !validDepth(kf->depth) ||
            kf->depth.width != camera.width || kf->depth.height != camera.height ||
            kf->pyramid.empty() || kf->pyramid.front().type() != CV_8UC1 ||
            kf->pyramid.front().size() != kf->depth.rho.size()) throw std::invalid_argument("非法点云关键帧");
        for (int y = 0; y < camera.height; ++y) for (int x = 0; x < camera.width; ++x) {
            if (kf->depth.valid.at<unsigned char>(y, x) != 1) continue;
            const double rho = kf->depth.rho.at<float>(y, x), sigma = kf->depth.sigma.at<float>(y, x);
            if (!std::isfinite(rho) || rho <= 0 || !std::isfinite(sigma) || sigma <= 0 || sigma / rho > max_relative_sigma) continue;
            if (color.require_neighbor) {
                bool supported = false;
                constexpr int radius = 6;
                for (int v = std::max(0,y-radius); !supported && v <= std::min(camera.height-1,y+radius); ++v) {
                    for (int u = std::max(0,x-radius); u <= std::min(camera.width-1,x+radius); ++u) {
                        if ((x == u && y == v) || kf->depth.valid.at<uchar>(v,u) != 1) continue;
                        const double other = kf->depth.rho.at<float>(v,u);
                        if (std::abs(rho-other) <= 0.08 * rho) {
                            supported = true;
                            break;
                        }
                    }
                }
                if (!supported) continue;
            }
            const Eigen::Vector3d local((x - camera.cx) / camera.fx / rho,
                                         (y - camera.cy) / camera.fy / rho, 1.0 / rho);
            const Eigen::Vector3d world = kf->transformToWorld(local);
            if (!world.allFinite()) continue;
            const auto gray = kf->pyramid.front().at<unsigned char>(y, x);
            cv::Vec3b rgb(gray, gray, gray);
            if (color.mode == CloudColorMode::kDepth) {
                const auto index = cv::saturate_cast<unsigned char>(255.0 * std::clamp(
                    (kf->scale / rho - color.min_depth) / (color.max_depth - color.min_depth), 0.0, 1.0));
                const auto bgr = palette.at<cv::Vec3b>(0, index);
                rgb = cv::Vec3b(bgr[2], bgr[1], bgr[0]);
            } else if (color.mode == CloudColorMode::kInverseDepth) {
                const auto index = cv::saturate_cast<unsigned char>(255.0 * std::clamp(
                    (rho - color.min_inverse_depth) /
                        (color.max_inverse_depth - color.min_inverse_depth),
                    0.0, 1.0));
                const auto bgr = palette.at<cv::Vec3b>(0, index);
                rgb = cv::Vec3b(bgr[2], bgr[1], bgr[0]);
            }
            points.push_back({world, rgb, kf->id});
        }
    }
    return points;
}

void writePly(const std::filesystem::path& path, const std::vector<CloudPoint>& points) {
    for (const auto& point : points) if (!point.world.allFinite()) throw std::invalid_argument("点云包含非有限坐标");
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    if (!out) throw std::runtime_error("无法创建 PLY 文件");
    out << "ply\nformat ascii 1.0\ncomment converged semi-dense keyframe points\nelement vertex " << points.size()
        << "\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    out << std::setprecision(17);
    for (const auto& point : points) out << point.world.x() << ' ' << point.world.y() << ' ' << point.world.z()
        << ' ' << int(point.rgb[0]) << ' ' << int(point.rgb[1]) << ' ' << int(point.rgb[2]) << '\n';
    out.close();
    if (!out) throw std::runtime_error("PLY 写入失败");
}

cv::Mat colorizeDepth(const DepthMap& depth, double min_depth, double max_depth) {
    if (!validDepth(depth) || !std::isfinite(min_depth) || min_depth <= 0 ||
        !std::isfinite(max_depth) || max_depth <= min_depth) throw std::invalid_argument("非法深度图或显示区间");
    cv::Mat intensity(depth.height, depth.width, CV_8U, cv::Scalar(0));
    cv::Mat mask(depth.height, depth.width, CV_8U, cv::Scalar(0));
    for (int y = 0; y < depth.height; ++y) for (int x = 0; x < depth.width; ++x) {
        const double rho = depth.rho.at<float>(y, x), sigma = depth.sigma.at<float>(y, x);
        const auto valid = depth.valid.at<unsigned char>(y, x);
        if ((valid != 1 && valid != 2) || !std::isfinite(rho) || rho <= 0 || !std::isfinite(sigma) || sigma <= 0) continue;
        mask.at<unsigned char>(y, x) = valid;
        intensity.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(
            255.0 * std::clamp((1.0 / rho - min_depth) / (max_depth - min_depth), 0.0, 1.0));
    }
    cv::Mat color;
    cv::applyColorMap(intensity, color, cv::COLORMAP_TURBO);
    color.setTo(cv::Scalar(0, 0, 0), mask == 0);
    color.setTo(cv::Scalar(80, 80, 80), mask == 2);
    return color;
}

cv::Mat renderPointCloud(const std::vector<CloudPoint>& points, const CameraIntrinsics& camera,
                         const Sim3& view_to_world, int point_radius) {
    if (!validCamera(camera) || !validPose(view_to_world)) throw std::invalid_argument("非法观察相机");
    if (point_radius < 0 || point_radius > 8) throw std::invalid_argument("非法点云显示半径");
    cv::Mat image(camera.height, camera.width, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat zbuffer(camera.height, camera.width, CV_64F, cv::Scalar(std::numeric_limits<double>::infinity()));
    for (const auto& point : points) {
        if (!point.world.allFinite()) continue;
        const Eigen::Vector3d p = view_to_world.rotation.transpose() *
                                 (point.world - view_to_world.translation) / view_to_world.scale;
        if (!p.allFinite() || p.z() <= 1e-9) continue;
        const double u = camera.fx * p.x() / p.z() + camera.cx;
        const double v = camera.fy * p.y() / p.z() + camera.cy;
        if (!std::isfinite(u) || !std::isfinite(v) || u < 0 || v < 0 ||
            u > camera.width - 1 || v > camera.height - 1) continue;
        const int x = static_cast<int>(std::round(u)), y = static_cast<int>(std::round(v));
        for (int dy = -point_radius; dy <= point_radius; ++dy) {
            for (int dx = -point_radius; dx <= point_radius; ++dx) {
                if (dx * dx + dy * dy > point_radius * point_radius) continue;
                const int px = x + dx, py = y + dy;
                if (px < 0 || py < 0 || px >= camera.width || py >= camera.height ||
                    p.z() >= zbuffer.at<double>(py, px)) continue;
                zbuffer.at<double>(py, px) = p.z();
                image.at<cv::Vec3b>(py, px) = cv::Vec3b(point.rgb[2], point.rgb[1], point.rgb[0]);
            }
        }
    }
    return image;
}

cv::Mat renderTrajectory(const std::vector<KeyframePtr>& keyframes, int width, int height) {
    if (width < 64 || height < 64) throw std::invalid_argument("轨迹画布太小");
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(20, 20, 20));
    if (keyframes.empty()) return image;
    for (const auto& kf : keyframes) {
        if (!kf || !validPose(sim3FromSE3(kf->T_wc, kf->scale))) throw std::invalid_argument("非法轨迹位姿");
    }
    // 选择投影范围更大的水平/垂直轴：相机朝 +Z 时常用 X-Y 或 X-Z 俯视图。
    double min_y = keyframes.front()->T_wc.translation().y();
    double max_y = min_y;
    double min_z = keyframes.front()->T_wc.translation().z();
    double max_z = min_z;
    for (const auto& kf : keyframes) {
        const Eigen::Vector3d& t = kf->T_wc.translation();
        min_y = std::min(min_y, t.y());
        max_y = std::max(max_y, t.y());
        min_z = std::min(min_z, t.z());
        max_z = std::max(max_z, t.z());
    }
    const bool use_y = (max_y - min_y) > (max_z - min_z);
    std::vector<Eigen::Vector2d> positions;
    positions.reserve(keyframes.size());
    for (const auto& kf : keyframes) {
        const Eigen::Vector3d& t = kf->T_wc.translation();
        positions.emplace_back(t.x(), use_y ? t.y() : t.z());
    }
    Eigen::Vector2d low = positions.front(), high = low;
    for (const auto& p : positions) { low = low.cwiseMin(p); high = high.cwiseMax(p); }
    const Eigen::Vector2d span = high - low;
    if (!span.allFinite()) throw std::invalid_argument("轨迹范围溢出");
    const double factor = std::min((width - 40.0) / std::max(1e-6, span.x()),
                                   (height - 40.0) / std::max(1e-6, span.y()));
    const Eigen::Vector2d center = 0.5 * low + 0.5 * high;
    cv::Point previous;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const Eigen::Vector2d p = (positions[i] - center) * factor;
        const cv::Point pixel(cvRound(width / 2.0 + p.x()), cvRound(height / 2.0 - p.y()));
        if (i) cv::line(image, previous, pixel, cv::Scalar(80, 200, 80), 1, cv::LINE_AA);
        cv::circle(image, pixel, 3, cv::Scalar(0, 180, 255), -1);
        previous = pixel;
    }
    cv::putText(image, use_y ? "World X-Y / keyframes" : "World X-Z / keyframes",
                {10, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {220, 220, 220});
    return image;
}
}  // namespace sdslam
