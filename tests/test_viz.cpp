#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include "sdslam/viz/visualization.h"

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (false)
int main() {
    using namespace sdslam;
    CameraIntrinsics k; k.width = k.height = 16; k.fx = k.fy = 10; k.cx = k.cy = 8;
    auto kf = std::make_shared<Keyframe>(); kf->id = 7;
    kf->pyramid.emplace_back(16, 16, CV_8U, cv::Scalar(128));
    kf->depth = {16, 16, cv::Mat::zeros(16, 16, CV_32F), cv::Mat::zeros(16, 16, CV_32F), cv::Mat::zeros(16, 16, CV_8U)};
    auto& d = kf->depth;
    d.rho.at<float>(8, 8) = 0.5f; d.sigma.at<float>(8, 8) = 0.01f; d.valid.at<unsigned char>(8, 8) = 1;
    d.rho.at<float>(8, 9) = 0.5f; d.sigma.at<float>(8, 9) = 0.01f; d.valid.at<unsigned char>(8, 9) = 2;
    auto points = extractPointCloud({kf}, k);
    CHECK(points.size() == 1 && points.front().keyframe_id == 7);
    CHECK((points.front().world - Eigen::Vector3d(0, 0, 2)).norm() < 1e-12);
    kf->scale = 3; kf->T_wc.translation() = Eigen::Vector3d(1, 2, 3);
    points = extractPointCloud({kf}, k);
    CHECK((points.front().world - Eigen::Vector3d(1, 2, 9)).norm() < 1e-12);
    const auto rendered = renderPointCloud(points, k, sim3FromSE3(kf->T_wc, kf->scale));
    CHECK(rendered.at<cv::Vec3b>(8, 8) == cv::Vec3b(128, 128, 128));
    // 旋转、平移、非单位尺度同时存在，当前相机反投影后应回到原像素。
    kf->T_wc.linear() = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitY()).toRotationMatrix();
    CloudColorOptions filtered;
    filtered.require_neighbor = true;
    CHECK(extractPointCloud({kf}, k, 0.25, filtered).empty());
    d.valid.at<uchar>(8,9) = 1;
    auto pair = extractPointCloud({kf}, k, 0.25, filtered);
    CHECK(pair.size() == 2);
    const Sim3 host = sim3FromSE3(kf->T_wc, kf->scale);
    auto view = host;
    view.scale = 1.5;
    view.translation += host.rotation * Eigen::Vector3d(0.6,0,0);
    const auto projected = renderPointCloud(pair, k, view);
    CHECK(projected.at<cv::Vec3b>(8,7)[0] == 128);
    CHECK(projected.at<cv::Vec3b>(8,8)[0] == 128);
    CHECK((relativeSim3(host,view).transform(Eigen::Vector3d(0,0,2)) - Eigen::Vector3d(-0.4,0,4)).norm() < 1e-10);
    d.valid.at<uchar>(8,9) = 2;
    kf->T_wc.linear().setIdentity();
    const auto color = colorizeDepth(d, 0.1, 10);
    CHECK(color.at<cv::Vec3b>(0, 0) == cv::Vec3b(0, 0, 0));
    CHECK(color.at<cv::Vec3b>(8, 9) == cv::Vec3b(80, 80, 80));
    CHECK(color.at<cv::Vec3b>(8, 8) != cv::Vec3b(80, 80, 80));
    CloudColorOptions depth_color{CloudColorMode::kDepth, 2.0, 6.0};
    // 当前 scale=3，光轴深度 2 的颜色应按世界长度 6 着色；T_wc.z 不参与颜色。
    const auto far_cloud = extractPointCloud({kf}, k, 0.25, depth_color);
    CHECK(far_cloud.size() == 1 && far_cloud.front().rgb == cv::Vec3b(122, 4, 3)); // TURBO 上端 RGB。
    CHECK(renderPointCloud(far_cloud, k, sim3FromSE3(kf->T_wc, kf->scale)).at<cv::Vec3b>(8, 8) == cv::Vec3b(3, 4, 122));
    kf->scale = 1;
    const auto near_cloud = extractPointCloud({kf}, k, 0.25, depth_color);
    CHECK(near_cloud.front().rgb == cv::Vec3b(48, 18, 59)); // TURBO 下端 RGB。
    CHECK(extractPointCloud({kf}, k).front().rgb == cv::Vec3b(128, 128, 128));
    kf->scale = 4;
    CHECK(extractPointCloud({kf}, k, 0.25, depth_color).front().rgb == far_cloud.front().rgb);
    kf->scale = 3;
    const auto depth_path = std::filesystem::temp_directory_path() / "sdslam_test_viz_depth.ply";
    writePly(depth_path, far_cloud);
    std::ifstream depth_input(depth_path);
    const std::string depth_text((std::istreambuf_iterator<char>(depth_input)), std::istreambuf_iterator<char>());
    CHECK(depth_text.find("1 2 9 122 4 3\n") != std::string::npos);
    depth_input.close(); std::filesystem::remove(depth_path);
    bool color_threw = false;
    depth_color.max_depth = depth_color.min_depth;
    try { extractPointCloud({kf}, k, 0.25, depth_color); } catch (const std::invalid_argument&) { color_threw = true; }
    CHECK(color_threw);
    points = {{{0, 0, 4}, {255, 0, 0}, 0}, {{0, 0, 2}, {0, 255, 0}, 1},
              {{0, 0, -1}, {0, 0, 255}, 2}};
    const auto occlusion = renderPointCloud(points, k, Sim3{});
    CHECK(occlusion.at<cv::Vec3b>(8, 8) == cv::Vec3b(0, 255, 0));
    // 深度感知点扩展时，近点必须遮住落入其 footprint 的远点颜色。
    points = {{{0, 0, 2}, {0, 255, 0}, 0}, {{0.4, 0, 4}, {255, 0, 0}, 1}};
    const auto splatted = renderPointCloud(points, k, Sim3{}, 1);
    CHECK(splatted.at<cv::Vec3b>(8, 9) == cv::Vec3b(0, 255, 0));
    bool radius_threw = false;
    try { renderPointCloud(points, k, Sim3{}, 9); } catch (const std::invalid_argument&) { radius_threw = true; }
    CHECK(radius_threw);
    points = {{{0, 0, 4}, {255, 0, 0}, 0}, {{0, 0, 2}, {0, 255, 0}, 1},
              {{0, 0, -1}, {0, 0, 255}, 2}};
    const auto path = std::filesystem::temp_directory_path() / "sdslam_test_viz.ply";
    writePly(path, points);
    std::ifstream input(path);
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    CHECK(text.find("element vertex 3\n") != std::string::npos);
    CHECK(text.find("0 0 2 0 255 0\n") != std::string::npos);
    input.close(); std::filesystem::remove(path);
    d.rho.at<float>(8, 8) = std::numeric_limits<float>::quiet_NaN();
    CHECK(extractPointCloud({kf}, k).empty());
    CHECK(colorizeDepth(d, 0.1, 10).at<cv::Vec3b>(8, 8) == cv::Vec3b(0, 0, 0));
    CHECK(renderTrajectory({kf}).size() == cv::Size(640, 480));
    bool threw = false;
    kf->scale = -1;
    try { extractPointCloud({kf}, k); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    std::cout << "test_viz passed: convergence mask, live Sim3, z-buffer, PLY, non-finite inputs\n";
    return 0;
}
