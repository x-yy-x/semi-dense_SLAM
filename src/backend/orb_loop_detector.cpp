#include "sdslam/backend/orb_loop_detector.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <random>

#include <Eigen/SVD>
#include <opencv2/calib3d.hpp>

namespace sdslam {
namespace {

// 取关键点附近最近的有效深度；半稠密深度在边缘处可能有空洞。
double depthAt(const DepthMap& depth, const cv::KeyPoint& keypoint) {
    if (depth.empty()) {
        return 0.0;
    }
    const int center_x = cvRound(keypoint.pt.x);
    const int center_y = cvRound(keypoint.pt.y);
    double nearest = 9.0, value = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = center_x + dx;
            const int y = center_y + dy;
            if (x < 0 || y < 0 || x >= depth.width || y >= depth.height) {
                continue;
            }
            // 只接受已收敛深度；valid=2 是宽先验，不能用于 Sim3/BA。
            if (depth.valid.at<unsigned char>(y, x) != 1) {
                continue;
            }
            const float rho = depth.rho.at<float>(y, x);
            const double distance = std::hypot(x-keypoint.pt.x, y-keypoint.pt.y);
            if (std::isfinite(rho) && rho > 1e-6f && distance < nearest) {
                nearest = distance;
                value = 1.0 / static_cast<double>(rho);
            }
        }
    }
    return value;
}

Eigen::Vector3d backProject(const cv::Point2f& pixel, double depth,
                            const CameraIntrinsics& intrinsics) {
    return Eigen::Vector3d(
        (pixel.x - intrinsics.cx) / intrinsics.fx * depth,
        (pixel.y - intrinsics.cy) / intrinsics.fy * depth, depth);
}

// Umeyama：求 target ≈ scale * R * source + t。
bool umeyama(const std::vector<Eigen::Vector3d>& source,
             const std::vector<Eigen::Vector3d>& target, Sim3* output) {
    const size_t count = source.size();
    if (count < 3 || target.size() != count) {
        return false;
    }
    Eigen::Vector3d source_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d target_mean = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < count; ++i) {
        source_mean += source[i];
        target_mean += target[i];
    }
    source_mean /= static_cast<double>(count);
    target_mean /= static_cast<double>(count);

    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    double source_variance = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const Eigen::Vector3d source_centered = source[i] - source_mean;
        const Eigen::Vector3d target_centered = target[i] - target_mean;
        covariance += target_centered * source_centered.transpose();
        source_variance += source_centered.squaredNorm();
    }
    covariance /= static_cast<double>(count);
    source_variance /= static_cast<double>(count);
    if (source_variance < 1e-12) {
        return false;
    }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    // 平面可以估计旋转；近共线的点会让垂直方向的旋转难以约束。
    if (svd.singularValues()[1] < 0.005 * svd.singularValues()[0]) return false;
    Eigen::Matrix3d correction = Eigen::Matrix3d::Identity();
    if (svd.matrixU().determinant() * svd.matrixV().determinant() < 0.0) {
        correction(2, 2) = -1.0;
    }
    const Eigen::Matrix3d rotation =
        svd.matrixU() * correction * svd.matrixV().transpose();
    double scale = 0.0;
    for (int i = 0; i < 3; ++i) {
        scale += svd.singularValues()(i) * correction(i, i);
    }
    scale /= source_variance;
    if (!std::isfinite(scale) || scale < 1e-6) {
        return false;
    }

    output->rotation = rotation;
    output->scale = scale;
    output->translation = target_mean - scale * (rotation * source_mean);
    return true;
}

double medianDepth(const std::vector<Eigen::Vector3d>& points) {
    if (points.empty()) {
        return 0.0;
    }
    std::vector<double> depths;
    depths.reserve(points.size());
    for (const auto& point : points) {
        depths.push_back(point.z());
    }
    const size_t middle = depths.size() / 2;
    std::nth_element(depths.begin(), depths.begin() + middle, depths.end());
    return depths[middle];
}

}  // namespace

OrbLoopDetector::OrbLoopDetector(const CameraIntrinsics& intrinsics,
                                 const BackendParams& params)
    : intrinsics_(intrinsics), params_(params) {
    orb_ = cv::ORB::create(params_.orb_features);
}

void OrbLoopDetector::extract(Keyframe& keyframe) const {
    if (!keyframe.orb_desc.empty() || keyframe.pyramid.empty()) {
        return;
    }
    orb_->detectAndCompute(keyframe.pyramid.front(), cv::noArray(),
                           keyframe.orb_kps, keyframe.orb_desc);
}

std::optional<LoopEdge> OrbLoopDetector::detect(
    const Keyframe& query,
    const std::vector<KeyframePtr>& history) const {
    if (query.orb_desc.empty() || query.depth.empty() ||
        history.size() <= static_cast<size_t>(params_.min_gap)) {
        return std::nullopt;
    }

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::optional<LoopEdge> best_loop;
    int best_inliers = 0;

    const size_t limit =
        history.size() > static_cast<size_t>(params_.min_gap)
            ? history.size() - static_cast<size_t>(params_.min_gap)
            : 0;
    for (size_t index = 0; index < limit; ++index) {
        const KeyframePtr& candidate = history[index];
        if (!candidate || candidate->id == query.id ||
            candidate->orb_desc.empty() || candidate->depth.empty()) {
            continue;
        }

        std::vector<std::vector<cv::DMatch>> knn_matches;
        matcher.knnMatch(query.orb_desc, candidate->orb_desc, knn_matches, 2);

        const auto passes_ratio = [&](const std::vector<cv::DMatch>& pair) {
            return pair.size() >= 2 && pair[0].distance < params_.ratio * pair[1].distance;
        };
        // 比率检验后先去重。完整反向匹配推迟到双向几何通过的少量描述子，
        // 免得每个历史候选都执行两次全量暴力匹配。
        std::vector<int> best_query(candidate->orb_desc.rows, -1);
        for (const auto& pair : knn_matches) {
            if (!passes_ratio(pair)) continue;
            const auto& match = pair[0];
            int& selected = best_query[match.trainIdx];
            if (selected < 0 || match.distance < knn_matches[selected][0].distance)
                selected = match.queryIdx;
        }

        std::vector<cv::Point2f> query_points;
        std::vector<cv::Point2f> candidate_points;
        std::vector<size_t> query_indices;
        std::vector<size_t> candidate_indices;
        for (const auto& pair : knn_matches) {
            if (!passes_ratio(pair) ||
                best_query[pair[0].trainIdx] != pair[0].queryIdx) {
                continue;
            }
            const cv::KeyPoint& query_keypoint =
                query.orb_kps[pair[0].queryIdx];
            const cv::KeyPoint& candidate_keypoint =
                candidate->orb_kps[pair[0].trainIdx];
            query_points.push_back(query_keypoint.pt);
            candidate_points.push_back(candidate_keypoint.pt);
            query_indices.push_back(static_cast<size_t>(pair[0].queryIdx));
            candidate_indices.push_back(
                static_cast<size_t>(pair[0].trainIdx));
        }

        if (static_cast<int>(query_points.size()) < params_.min_matches) {
            continue;
        }

        std::vector<unsigned char> inlier_mask;
        const cv::Mat fundamental = cv::findFundamentalMat(
            query_points, candidate_points, cv::FM_RANSAC, 3.0, 0.99,
            inlier_mask);
        if (fundamental.empty()) {
            continue;
        }
        int geometric_inliers = 0;
        for (unsigned char value : inlier_mask) {
            if (value != 0) {
                ++geometric_inliers;
            }
        }
        if (geometric_inliers < params_.min_inliers) {
            continue;
        }

        std::vector<Eigen::Vector3d> source;
        std::vector<Eigen::Vector3d> target;
        std::vector<size_t> correspondences;
        for (size_t i = 0; i < query_indices.size(); ++i) {
            if (inlier_mask[i] == 0) {
                continue;
            }
            const double query_depth =
                depthAt(query.depth, query.orb_kps[query_indices[i]]);
            const double candidate_depth =
                depthAt(candidate->depth,
                        candidate->orb_kps[candidate_indices[i]]);
            if (query_depth <= 0.0 || candidate_depth <= 0.0) {
                continue;
            }
            source.push_back(
                backProject(query_points[i], query_depth, intrinsics_));
            target.push_back(
                backProject(candidate_points[i], candidate_depth, intrinsics_));
            correspondences.push_back(i);
        }
        if (static_cast<int>(source.size()) < params_.min_3d_pairs) {
            continue;
        }

        const double depth_scale = medianDepth(source);
        const double threshold =
            std::max(params_.ransac_threshold * depth_scale, 1e-3);
        const auto similarity = estimateSim3(
            source, target, threshold, params_.min_3d_pairs);
        if (!similarity) {
            continue;
        }
        if (similarity->scale < 0.2 || similarity->scale > 5.0) {
            continue;
        }

        const auto inverse = similarity->inverse();
        const auto reprojection = [&](const Eigen::Vector3d& p, cv::Point2f pixel) {
            if (!(p.z() > 1e-8)) return false;
            return std::hypot(intrinsics_.fx*p.x()/p.z()+intrinsics_.cx-pixel.x,
                              intrinsics_.fy*p.y()/p.z()+intrinsics_.cy-pixel.y) <= 3.0;
        };
        const auto cell = [&](cv::Point2f p) {
            return std::clamp(int(p.x*4/intrinsics_.width),0,3) +
                4*std::clamp(int(p.y*3/intrinsics_.height),0,2);
        };
        // 2D 内点数量不能代表 Sim3 质量。在双向投影和 3D 一致的内点上排名，
        // 并排除只集中在局部小区域的候选。
        cv::Mat reverse_descriptors;
        std::vector<size_t> geometrically_verified;
        for (size_t i = 0; i < source.size(); ++i) {
            const auto p = similarity->transform(source[i]);
            const size_t j = correspondences[i];
            if ((p-target[i]).norm() >= threshold ||
                !reprojection(p,candidate_points[j]) ||
                !reprojection(inverse.transform(target[i]), query_points[j])) continue;
            geometrically_verified.push_back(j);
        }
        if (geometrically_verified.size() < static_cast<size_t>(params_.min_3d_pairs) ||
            geometrically_verified.size() < 0.55*source.size()) continue;
        for (size_t j : geometrically_verified)
            reverse_descriptors.push_back(candidate->orb_desc.row(int(candidate_indices[j])));
        std::vector<cv::DMatch> reverse;
        matcher.match(reverse_descriptors, query.orb_desc, reverse);
        std::bitset<12> query_cells, candidate_cells;
        int verified = 0;
        for (const auto& m : reverse) {
            const size_t j = geometrically_verified[m.queryIdx];
            if (static_cast<size_t>(m.trainIdx) != query_indices[j]) continue;
            query_cells.set(cell(query_points[j]));
            candidate_cells.set(cell(candidate_points[j]));
            ++verified;
        }
        if (verified < params_.min_3d_pairs || verified < 0.55*source.size() ||
            query_cells.count() < 3 || candidate_cells.count() < 3) continue;

        if (verified > best_inliers) {
            best_inliers = verified;
            LoopEdge edge;
            edge.from = query.id;
            edge.to = candidate->id;
            edge.T_from_to = *similarity;
            edge.chi2 = static_cast<double>(verified);
            best_loop = edge;
        }
    }
    return best_loop;
}

std::optional<Sim3> OrbLoopDetector::estimateSim3(
    const std::vector<Eigen::Vector3d>& source,
    const std::vector<Eigen::Vector3d>& target, double inlier_threshold,
    int min_inliers, int max_iterations) {
    if (source.size() < 4 || source.size() != target.size()) {
        return std::nullopt;
    }

    std::mt19937 generator(2024);
    std::uniform_int_distribution<size_t> distribution(0, source.size() - 1);

    Sim3 best;
    int best_inliers = 0;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        std::vector<size_t> sample;
        while (sample.size() < 4) {
            const size_t index = distribution(generator);
            if (std::find(sample.begin(), sample.end(), index) ==
                sample.end()) {
                sample.push_back(index);
            }
        }
        std::vector<Eigen::Vector3d> sample_source;
        std::vector<Eigen::Vector3d> sample_target;
        for (size_t index : sample) {
            sample_source.push_back(source[index]);
            sample_target.push_back(target[index]);
        }
        Sim3 candidate;
        if (!umeyama(sample_source, sample_target, &candidate)) {
            continue;
        }
        int inliers = 0;
        for (size_t i = 0; i < source.size(); ++i) {
            if ((candidate.transform(source[i]) - target[i]).norm() <
                inlier_threshold) {
                ++inliers;
            }
        }
        if (inliers > best_inliers) {
            best_inliers = inliers;
            best = candidate;
        }
    }

    if (best_inliers < min_inliers) {
        return std::nullopt;
    }

    // 用全部内点重估一次，降低采样带来的偏差。
    std::vector<Eigen::Vector3d> refined_source;
    std::vector<Eigen::Vector3d> refined_target;
    for (size_t i = 0; i < source.size(); ++i) {
        if ((best.transform(source[i]) - target[i]).norm() <
            inlier_threshold) {
            refined_source.push_back(source[i]);
            refined_target.push_back(target[i]);
        }
    }
    Sim3 refined;
    if (umeyama(refined_source, refined_target, &refined)) {
        best = refined;
    }
    return best;
}

}  // namespace sdslam
