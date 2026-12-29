#pragma once

#include <string>

#include "sdslam/core/camera.h"

namespace sdslam {

// 运行入口参数，对应 config/app.yaml 与命令行。
struct AppParams {
    std::string source = "tum";
    std::string path;
    int usb_index = 0;
    int max_width = 640;
    int max_frames = 0;
    bool display = true;
    double fps = 30.0;
};

struct FrontendParams {
    int pyramid_levels = 4;
    int max_pixels_per_level = 3000;
    double gradient_threshold = 10.0;
    double huber_delta = 5.0;
    int max_iterations = 10;
    double lm_lambda_init = 1e-3;
};

struct MappingParams {
    double rho_min = 0.05;
    double rho_max = 5.0;
    int zncc_window = 5;
    double sigma_pixel = 1.0;
    double convergence_sigma = 0.01;
    double keyframe_translation_ratio = 0.1;
    double keyframe_rotation_deg = 8.0;
};

// 回环与全局 BA 参数，对应 config/backend.yaml。
struct BackendParams {
    int orb_features = 500;
    float ratio = 0.75f;
    int min_matches = 40;
    int min_inliers = 25;
    int min_gap = 20;
    int min_3d_pairs = 20;
    double ransac_threshold = 0.05;
    double huber_delta = 1.0;
    int max_iterations = 30;
    bool enable_global_ba = false;
    int max_ba_points_per_keyframe = 300;
    bool refine_depth_tracks = false;
    bool paired_planes = false;
    double surface_depth_weight = 0.0;  // 观测间对数深度差到像素残差的比例。
};

// 从 YAML 读取相机内参；文件或字段缺失时按图像尺寸给默认值。
CameraIntrinsics loadCameraIntrinsics(const std::string& path,
                                      int width = 640,
                                      int height = 480);

AppParams loadAppParams(const std::string& path);
FrontendParams loadFrontendParams(const std::string& path);
MappingParams loadMappingParams(const std::string& path);
BackendParams loadBackendParams(const std::string& path);

}  // namespace sdslam
