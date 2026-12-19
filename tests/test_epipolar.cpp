#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

#include <opencv2/imgproc.hpp>

#include "sdslam/mapping/epipolar_search.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

namespace {

// 所有观测来自独立的平面单应性渲染，不向匹配器提供真值像素。
sdslam::CameraIntrinsics makeCamera() {
    sdslam::CameraIntrinsics camera;
    camera.fx = 250.0;
    camera.fy = 255.0;
    camera.cx = 160.0;
    camera.cy = 120.0;
    camera.width = 320;
    camera.height = 240;
    return camera;
}

// 固定种子纹理，平滑到亚像素插值可辨识的频段，并为曝光变化保留动态范围。
cv::Mat makeTexture() {
    cv::Mat texture(240, 320, CV_8UC1);
    cv::RNG generator(20261213);
    generator.fill(texture, cv::RNG::UNIFORM, 40, 180);
    cv::GaussianBlur(texture, texture, cv::Size(3, 3), 0.7);
    return texture;
}

// Z=常数平面的单应性 H=K_c(sR+t*n^T/Z)K_r^-1；黑色边界不参与测试网格。
cv::Mat render(const cv::Mat& reference, const sdslam::CameraIntrinsics& camera_reference,
               const sdslam::CameraIntrinsics& camera_current, const sdslam::Sim3& transform,
               double depth) {
    const Eigen::Matrix3d plane = transform.scale * transform.rotation +
        transform.translation * Eigen::Vector3d::UnitZ().transpose() / depth;
    cv::Mat plane_cv(3, 3, CV_64F);
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) plane_cv.at<double>(row, col) = plane(row, col);
    }
    const cv::Mat homography = camera_current.K() * plane_cv * camera_reference.K().inv();
    cv::Mat current;
    cv::warpPerspective(reference, current, homography,
                        cv::Size(camera_current.width, camera_current.height), cv::INTER_LINEAR);
    return current;
}

// 真值由三维点投影求出，与匹配器的极线裁剪及采样过程独立。
Eigen::Vector2d expectedPixel(const Eigen::Vector2d& pixel,
                              const sdslam::CameraIntrinsics& camera_reference,
                              const sdslam::CameraIntrinsics& camera_current,
                              const sdslam::Sim3& transform, double depth) {
    const Eigen::Vector3d point((pixel.x() - camera_reference.cx) / camera_reference.fx * depth,
                                (pixel.y() - camera_reference.cy) / camera_reference.fy * depth, depth);
    const Eigen::Vector3d current = transform.transform(point);
    return Eigen::Vector2d(camera_current.fx * current.x() / current.z() + camera_current.cx,
                           camera_current.fy * current.y() / current.z() + camera_current.cy);
}

// 每个场景固定 100 个候选，失败也计入分母，避免只筛选成功点汇报精度。
int checkScene(const char* name, const cv::Mat& reference, const cv::Mat& current,
               const sdslam::CameraIntrinsics& camera_reference,
               const sdslam::CameraIntrinsics& camera_current,
               const sdslam::Sim3& transform, double depth) {
    int accepted = 0;
    int accurate = 0;
    double max_pixel_error = 0.0;
    for (int row = 0; row < 10; ++row) {
        for (int col = 0; col < 10; ++col) {
            const Eigen::Vector2d pixel(90.0 + 14.0 * col, 55.0 + 13.0 * row);
            const auto result = sdslam::searchEpipolar(reference, current, pixel,
                camera_reference, camera_current, transform, 0.12, 0.45);
            if (result.status != sdslam::EpipolarSearchStatus::kSuccess) continue;
            ++accepted;
            const double pixel_error = (result.pixel_current - expectedPixel(pixel,
                camera_reference, camera_current, transform, depth)).norm();
            max_pixel_error = std::max(max_pixel_error, pixel_error);
            if (std::abs(result.geometry.depth_reference - depth) / depth < 0.05 &&
                pixel_error < 0.5) ++accurate;
            CHECK(result.samples <= 512);
            CHECK(result.geometry.status == sdslam::TriangulationStatus::kSuccess);
            CHECK(std::isfinite(result.geometry.rho_reference));
        }
    }
    std::cout << name << ": accepted=" << accepted << "/100, depth error < 5% and pixel error < 0.5="
              << accurate << "/100, max accepted pixel error=" << max_pixel_error << "\n";
    CHECK(accepted >= 80);
    CHECK(accurate >= 80);
    return 0;
}

}  // namespace

int main() {
    using sdslam::EpipolarSearchStatus;
    const auto camera = makeCamera();
    const cv::Mat reference = makeTexture();
    const Eigen::Vector2d pixel(160.0, 120.0);
    const double depth = 3.7;
    sdslam::Sim3 transform;
    transform.translation.x() = -0.2;
    const cv::Mat current = render(reference, camera, camera, transform, depth);
    CHECK(checkScene("horizontal", reference, current, camera, camera, transform, depth) == 0);
    cv::Mat brighter;
    current.convertTo(brighter, CV_8U, 1.15, 12.0);
    CHECK(checkScene("affine brightness", reference, brighter, camera, camera, transform, depth) == 0);

    auto vertical = transform;
    vertical.translation = Eigen::Vector3d(0.0, 0.2, 0.0);
    CHECK(checkScene("vertical", reference, render(reference, camera, camera, vertical, depth),
                     camera, camera, vertical, depth) == 0);
    auto diagonal = transform;
    diagonal.translation = Eigen::Vector3d(0.22, -0.13, 0.0);
    CHECK(checkScene("diagonal", reference, render(reference, camera, camera, diagonal, depth),
                     camera, camera, diagonal, depth) == 0);

    auto scaled = transform;
    scaled.scale = 1.6;
    scaled.translation = Eigen::Vector3d(-0.35, 0.03, 0.02);
    scaled.rotation = Eigen::AngleAxisd(0.015, Eigen::Vector3d::UnitY()).toRotationMatrix();
    auto other_camera = camera;
    other_camera.fx = 253.0;
    other_camera.fy = 258.0;
    other_camera.cx = 158.0;
    CHECK(checkScene("Sim3 and different K", reference,
                     render(reference, camera, other_camera, scaled, depth),
                     camera, other_camera, scaled, depth) == 0);

    // 非连续 ROI 应与连续输入得到完全相同的结果，不假定图像行跨度。
    cv::Mat padded_ref(250, 340, CV_8UC1, cv::Scalar(0));
    cv::Mat padded_cur(250, 340, CV_8UC1, cv::Scalar(0));
    cv::Mat roi_ref = padded_ref(cv::Rect(5, 5, 320, 240));
    cv::Mat roi_cur = padded_cur(cv::Rect(5, 5, 320, 240));
    reference.copyTo(roi_ref);
    current.copyTo(roi_cur);
    CHECK(!roi_ref.isContinuous());
    const auto ordinary = sdslam::searchEpipolar(reference, current, pixel, camera, camera, transform, 0.12, 0.45);
    const auto roi = sdslam::searchEpipolar(roi_ref, roi_cur, pixel, camera, camera, transform, 0.12, 0.45);
    CHECK(ordinary.status == EpipolarSearchStatus::kSuccess);
    CHECK(roi.status == ordinary.status);
    CHECK((roi.pixel_current - ordinary.pixel_current).norm() < 1e-12);
    CHECK(std::abs(roi.geometry.rho_reference - ordinary.geometry.rho_reference) < 1e-12);

    const cv::Mat flat(reference.size(), CV_8UC1, cv::Scalar(100));
    CHECK(sdslam::searchEpipolar(flat, current, pixel, camera, camera, transform, 0.12, 0.45).status ==
          EpipolarSearchStatus::kLowTexture);
    CHECK(sdslam::searchEpipolar(reference, flat, pixel, camera, camera, transform, 0.12, 0.45).status ==
          EpipolarSearchStatus::kLowTexture);

    // 强纹理但沿水平极线恒定：孔径问题不能产生可靠深度。
    cv::Mat stripes(reference.size(), CV_8UC1);
    for (int y = 0; y < stripes.rows; ++y) {
        stripes.row(y).setTo(cv::Scalar(100.0 + 40.0 * std::sin(0.7 * y)));
    }
    CHECK(sdslam::searchEpipolar(stripes, stripes, pixel, camera, camera, transform, 0.12, 0.45).status ==
          EpipolarSearchStatus::kAmbiguousMatch);
    // 周期纹理存在多个空间分离的同分峰，不能仅依赖最佳分数。
    cv::Mat repeated(reference.size(), CV_8UC1);
    cv::RNG generator(7);
    cv::Mat tile(240, 8, CV_8UC1);
    generator.fill(tile, cv::RNG::UNIFORM, 30, 220);
    for (int x = 0; x < repeated.cols; ++x) tile.col(x % 8).copyTo(repeated.col(x));
    const auto repeated_current = render(repeated, camera, camera, transform, 5.0);
    CHECK(sdslam::searchEpipolar(repeated, repeated_current, pixel, camera, camera, transform, 0.05, 0.8).status ==
          EpipolarSearchStatus::kAmbiguousMatch);

    auto result = sdslam::searchEpipolar(reference, current, Eigen::Vector2d(1.0, 1.0),
                                        camera, camera, transform, 0.12, 0.45);
    CHECK(result.status == EpipolarSearchStatus::kOutOfBounds);
    CHECK(result.pixel_current.isZero() && result.geometry.rho_reference == 0.0);
    auto rotation_only = sdslam::Sim3::Identity();
    rotation_only.rotation = scaled.rotation;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera,
          rotation_only, 0.12, 0.45).status == EpipolarSearchStatus::kInsufficientBaseline);
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera,
          transform, 0.27, 0.27001).status == EpipolarSearchStatus::kInsufficientSearchLength);
    auto axial = transform;
    axial.translation = Eigen::Vector3d(0.0, 0.0, 0.2);
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera,
          axial, 0.12, 0.45).status == EpipolarSearchStatus::kInsufficientSearchLength);

    sdslam::EpipolarSearchOptions options;
    options.max_search_length_pixels = 5.0;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, transform,
          0.12, 0.45, options).status == EpipolarSearchStatus::kSearchLimitExceeded);
    options = {};
    options.max_samples = 3;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, transform,
          0.12, 0.45, options).status == EpipolarSearchStatus::kSearchLimitExceeded);
    options = {};
    options.zncc_window = 4;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, transform,
          0.12, 0.45, options).status == EpipolarSearchStatus::kInvalidInput);
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, transform,
          0.45, 0.12).status == EpipolarSearchStatus::kInvalidInput);
    CHECK(sdslam::searchEpipolar(cv::Mat(), current, pixel, camera, camera, transform,
          0.12, 0.45).status == EpipolarSearchStatus::kInvalidInput);
    auto bad_camera = camera;
    bad_camera.k1 = 0.1;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, bad_camera, camera, transform,
          0.12, 0.45).status == EpipolarSearchStatus::kInvalidInput);
    auto bad_transform = transform;
    bad_transform.scale = std::numeric_limits<double>::quiet_NaN();
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, bad_transform,
          0.12, 0.45).status == EpipolarSearchStatus::kInvalidInput);

    // 整个深度区间位于当前相机后方，或投影完全在视口外。
    auto invisible = transform;
    invisible.translation.z() = -20.0;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, invisible,
          0.12, 0.45).status == EpipolarSearchStatus::kNoVisibleInterval);
    invisible = transform;
    invisible.translation.x() = -100.0;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera, invisible,
          0.12, 0.45).status == EpipolarSearchStatus::kNoVisibleInterval);

    // rho 区间一部分越过当前相机平面，必须保留可见子区间再搜索。
    auto crossing = transform;
    crossing.translation.z() = -0.1;
    options = {};
    options.max_search_length_pixels = 400.0;
    options.max_samples = 800;
    const cv::Mat crossing_image = render(reference, camera, camera, crossing, depth);
    result = sdslam::searchEpipolar(reference, crossing_image, pixel, camera, camera,
                                    crossing, 0.12, 15.0, options);
    CHECK(result.status == EpipolarSearchStatus::kSuccess);
    CHECK(std::abs(result.geometry.depth_reference - depth) / depth < 0.05);
    CHECK(result.samples <= options.max_samples);

    // 正深度但远端投影超出图像的区间，仍应找到内部的真实峰。
    result = sdslam::searchEpipolar(reference, current, pixel, camera, camera,
                                    transform, 0.12, 5.0, options);
    CHECK(result.status == EpipolarSearchStatus::kSuccess);
    CHECK(std::abs(result.geometry.depth_reference - depth) / depth < 0.05);

    // 真实峰恰在搜索边界时，缺少双侧支持，不输出过度自信的深度。
    const cv::Mat boundary_image = render(reference, camera, camera, transform, 5.0);
    CHECK(sdslam::searchEpipolar(reference, boundary_image, pixel, camera, camera,
          transform, 0.2, 0.4).status == EpipolarSearchStatus::kBoundaryMatch);
    cv::Mat unrelated;
    cv::flip(current, unrelated, 0);
    options = {};
    options.min_zncc = 0.99;
    CHECK(sdslam::searchEpipolar(reference, unrelated, pixel, camera, camera,
          transform, 0.12, 0.45, options).status == EpipolarSearchStatus::kNoMatch);
    options = {};
    options.min_directional_gradient = 1000.0;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera,
          transform, 0.12, 0.45, options).status == EpipolarSearchStatus::kLowTexture);

    // 无效图像类型、尺寸和数值都必须在图像采样前拒绝。
    cv::Mat wrong_type;
    reference.convertTo(wrong_type, CV_32F);
    CHECK(sdslam::searchEpipolar(wrong_type, current, pixel, camera, camera,
          transform, 0.12, 0.45).status == EpipolarSearchStatus::kInvalidInput);
    bad_camera = camera;
    bad_camera.width -= 1;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, bad_camera,
          transform, 0.12, 0.45).status == EpipolarSearchStatus::kInvalidInput);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(sdslam::searchEpipolar(reference, current, Eigen::Vector2d(nan, 120.0),
          camera, camera, transform, 0.12, 0.45).status == EpipolarSearchStatus::kInvalidInput);
    options = {};
    options.geometry.min_baseline = -1.0;
    CHECK(sdslam::searchEpipolar(reference, current, pixel, camera, camera,
          transform, 0.12, 0.45, options).status == EpipolarSearchStatus::kInvalidInput);

    std::cout << "test_epipolar passed\n";
    return 0;
}
