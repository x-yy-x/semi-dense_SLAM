#pragma once

#include "sdslam/core/types.h"

namespace sdslam {
namespace mapping_detail {

// DepthMap::empty() 仅检查 rho；消费公共深度前还必须核对全部类型和尺寸。
inline bool validDepthLayout(const DepthMap& depth) {
    return depth.width > 0 && depth.height > 0 &&
           depth.rho.type() == CV_32FC1 && depth.sigma.type() == CV_32FC1 &&
           depth.valid.type() == CV_8UC1 &&
           depth.rho.cols == depth.width && depth.rho.rows == depth.height &&
           depth.sigma.size() == depth.rho.size() && depth.valid.size() == depth.rho.size();
}

}  // namespace mapping_detail
}  // namespace sdslam
