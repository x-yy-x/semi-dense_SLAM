#include <cmath>
#include <iostream>
#include <stdexcept>
#include "sdslam/camera/calibration.h"
#include "sdslam/frontend/preprocessor.h"

#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL: " #c << " line " << __LINE__ << '\n'; return 1; } } while (false)

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const auto intrinsics = sdslam::loadCalibration(argv[1], cv::Size(640, 480));
    CHECK(std::abs(intrinsics.fx - 2794.0587714893695 * 640 / 4096) < 1e-9);
    CHECK(std::abs(intrinsics.cy - 1500.3568136566698 * 480 / 3072) < 1e-9);
    CHECK(std::abs(intrinsics.k3 + 0.28112113183215054) < 1e-12);
    bool rejected = false;
    try { sdslam::loadCalibration(argv[1], cv::Size(640, 360)); }
    catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);

    sdslam::PreprocessConfig config;
    config.max_pixels_per_level = 100;
    sdslam::Preprocessor preprocessor(config);
    cv::Mat gray(480, 640, CV_8UC1, cv::Scalar(100));
    auto result = preprocessor.process(gray, intrinsics.K());
    CHECK(result.pyramid.size() == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(result.pyramid[i].cols == (640 >> i));
        CHECK(result.pyramid[i].rows == (480 >> i));
        CHECK(result.pixels[i].empty());
        CHECK(std::abs(result.intrinsics[i].at<double>(0, 0) - intrinsics.fx / (1 << i)) < 1e-9);
        CHECK(result.intrinsics[i].at<double>(2, 2) == 1.0);
    }
    // 合成垂直边缘：选点必须靠近该边缘，而不能来自无纹理区域。
    gray.setTo(0);
    gray.colRange(320, 640).setTo(255);
    result = preprocessor.process(gray, intrinsics.K());
    CHECK(!result.pixels[0].empty());
    for (const auto& pixels : result.pixels) CHECK(pixels.size() <= 100);
    for (const auto& p : result.pixels[0]) CHECK(std::abs(p.x - 320) <= 3);
    std::cout << "test_frontend passed\n";
    return 0;
}
