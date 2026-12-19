#pragma once

#include <string>
#include "sdslam/core/camera.h"

namespace sdslam {

// 从 OpenCV YAML 读取标定并缩放至实际输入尺寸；裁切/旋转导致宽高比变化时报错。
// 输入必须来自相同镜头、相同视场；同宽高比不能保证不同拍摄模式的标定通用。
CameraIntrinsics loadCalibration(const std::string& path, cv::Size image_size);

}  // namespace sdslam
