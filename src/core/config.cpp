#include "sdslam/core/config.h"

#include <iostream>

#include <opencv2/core.hpp>

namespace sdslam {
namespace {

template <typename T>
void readNode(const cv::FileStorage& storage, const char* key, T* value) {
    const cv::FileNode node = storage[key];
    if (!node.empty()) {
        node >> *value;
    }
}

}  // namespace

CameraIntrinsics loadCameraIntrinsics(const std::string& path, int width,
                                      int height) {
    CameraIntrinsics intrinsics;
    intrinsics.width = width;
    intrinsics.height = height;
    intrinsics.fx = 0.8 * width;
    intrinsics.fy = 0.8 * width;
    intrinsics.cx = 0.5 * width;
    intrinsics.cy = 0.5 * height;

    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        std::cout << "未找到相机参数文件，使用默认内参: " << path << "\n";
        return intrinsics;
    }

    cv::Mat camera_matrix;
    cv::Mat distortion;
    storage["camera_matrix"] >> camera_matrix;
    storage["distortion_coefficients"] >> distortion;
    if (!camera_matrix.empty() && camera_matrix.rows == 3 &&
        camera_matrix.cols == 3) {
        intrinsics.fx = camera_matrix.at<double>(0, 0);
        intrinsics.fy = camera_matrix.at<double>(1, 1);
        intrinsics.cx = camera_matrix.at<double>(0, 2);
        intrinsics.cy = camera_matrix.at<double>(1, 2);
    }
    if (!distortion.empty()) {
        const double* coefficients = distortion.ptr<double>(0);
        const int count = static_cast<int>(distortion.total());
        if (count > 0) intrinsics.k1 = coefficients[0];
        if (count > 1) intrinsics.k2 = coefficients[1];
        if (count > 2) intrinsics.p1 = coefficients[2];
        if (count > 3) intrinsics.p2 = coefficients[3];
        if (count > 4) intrinsics.k3 = coefficients[4];
    }
    return intrinsics;
}

AppParams loadAppParams(const std::string& path) {
    AppParams params;
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        return params;
    }
    readNode(storage, "source", &params.source);
    readNode(storage, "path", &params.path);
    readNode(storage, "usb_index", &params.usb_index);
    readNode(storage, "max_width", &params.max_width);
    readNode(storage, "max_frames", &params.max_frames);
    readNode(storage, "fps", &params.fps);
    int display = params.display ? 1 : 0;
    readNode(storage, "display", &display);
    params.display = display != 0;
    return params;
}

FrontendParams loadFrontendParams(const std::string& path) {
    FrontendParams params;
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        return params;
    }
    readNode(storage, "pyramid_levels", &params.pyramid_levels);
    readNode(storage, "max_pixels_per_level", &params.max_pixels_per_level);
    readNode(storage, "gradient_threshold", &params.gradient_threshold);
    readNode(storage, "huber_delta", &params.huber_delta);
    readNode(storage, "max_iterations", &params.max_iterations);
    readNode(storage, "lm_lambda_init", &params.lm_lambda_init);
    return params;
}

MappingParams loadMappingParams(const std::string& path) {
    MappingParams params;
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        return params;
    }
    readNode(storage, "rho_min", &params.rho_min);
    readNode(storage, "rho_max", &params.rho_max);
    readNode(storage, "zncc_window", &params.zncc_window);
    readNode(storage, "sigma_pixel", &params.sigma_pixel);
    readNode(storage, "convergence_sigma", &params.convergence_sigma);
    readNode(storage, "keyframe_translation_ratio",
             &params.keyframe_translation_ratio);
    readNode(storage, "keyframe_rotation_deg", &params.keyframe_rotation_deg);
    return params;
}

BackendParams loadBackendParams(const std::string& path) {
    BackendParams params;
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        return params;
    }
    readNode(storage, "orb_features", &params.orb_features);
    readNode(storage, "ratio", &params.ratio);
    readNode(storage, "min_matches", &params.min_matches);
    readNode(storage, "min_inliers", &params.min_inliers);
    readNode(storage, "min_gap", &params.min_gap);
    readNode(storage, "min_3d_pairs", &params.min_3d_pairs);
    readNode(storage, "ransac_threshold", &params.ransac_threshold);
    readNode(storage, "huber_delta", &params.huber_delta);
    readNode(storage, "max_iterations", &params.max_iterations);
    int enable_global_ba = params.enable_global_ba ? 1 : 0;
    readNode(storage, "enable_global_ba", &enable_global_ba);
    params.enable_global_ba = enable_global_ba != 0;
    int refine = 0;
    readNode(storage, "refine_depth_tracks", &refine);
    params.refine_depth_tracks = refine != 0;
    int planes = 0;
    readNode(storage, "paired_planes", &planes);
    params.paired_planes = planes != 0;
    readNode(storage, "surface_depth_weight", &params.surface_depth_weight);
    readNode(storage, "max_ba_points_per_keyframe",
             &params.max_ba_points_per_keyframe);
    return params;
}

}  // namespace sdslam
