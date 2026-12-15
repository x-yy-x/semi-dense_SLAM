#include "sdslam/camera/calibration.h"

#include <cmath>
#include <stdexcept>

namespace sdslam {

CameraIntrinsics loadCalibration(const std::string& path, cv::Size image_size) {
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) throw std::runtime_error("无法读取标定: " + path);
    int width = 0, height = 0;
    storage["image_width"] >> width;
    storage["image_height"] >> height;
    cv::Mat K, D;
    storage["camera_matrix"] >> K;
    storage["distortion_coefficients"] >> D;
    if (width <= 0 || height <= 0 || image_size.width <= 0 || image_size.height <= 0 ||
        K.rows != 3 || K.cols != 3 || K.channels() != 1 || D.total() != 5 || D.channels() != 1) {
        throw std::runtime_error("标定字段错误：需要尺寸、3x3 K 和 5 个畸变系数");
    }
    K.convertTo(K, CV_64F);
    D = D.reshape(1, 1);
    D.convertTo(D, CV_64F);
    if (!cv::checkRange(K) || !cv::checkRange(D) || K.at<double>(0, 0) <= 0 ||
        K.at<double>(1, 1) <= 0) throw std::runtime_error("标定含无效数值");
    const double sx = static_cast<double>(image_size.width) / width;
    const double sy = static_cast<double>(image_size.height) / height;
    if (std::abs(sx / sy - 1.0) > 0.01) {
        throw std::runtime_error("输入与标定宽高比不同：请为当前视频裁切/朝向重新标定");
    }
    CameraIntrinsics result;
    result.width = image_size.width;
    result.height = image_size.height;
    result.fx = K.at<double>(0, 0) * sx;
    result.fy = K.at<double>(1, 1) * sy;
    result.cx = K.at<double>(0, 2) * sx;
    result.cy = K.at<double>(1, 2) * sy;
    const double* d = D.ptr<double>();
    result.k1 = d[0]; result.k2 = d[1]; result.p1 = d[2]; result.p2 = d[3]; result.k3 = d[4];
    return result;
}

}  // namespace sdslam
