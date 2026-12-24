#include "sdslam/backend/global_ba.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <Eigen/Sparse>

#include "sdslam/core/geometry.h"

#ifdef SDSLAM_WITH_CERES
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#endif

namespace sdslam {

#ifdef SDSLAM_WITH_CERES
namespace {

// 位姿参数为 angle-axis(3) + translation(3)，点参数为世界系 3D 坐标。
struct ReprojectionError {
    ReprojectionError(const Eigen::Vector2d& observation,
                      const CameraIntrinsics& intrinsics, double point_scale)
        : observed_x(observation.x()),
          observed_y(observation.y()),
          fx(intrinsics.fx),
          fy(intrinsics.fy),
          cx(intrinsics.cx),
          cy(intrinsics.cy),
          point_scale(point_scale) {}

    template <typename T>
    bool operator()(const T* const pose, const T* const point,
                    T* residuals) const {
        const T scaled_point[3] = {T(point_scale) * point[0],
                                   T(point_scale) * point[1],
                                   T(point_scale) * point[2]};
        T rotated[3];
        ceres::AngleAxisRotatePoint(pose, scaled_point, rotated);
        rotated[0] += pose[3];
        rotated[1] += pose[4];
        rotated[2] += pose[5];
        if (rotated[2] <= T(1e-8)) {
            residuals[0] = T(0.0);
            residuals[1] = T(0.0);
            return true;
        }
        residuals[0] = T(fx) * rotated[0] / rotated[2] + T(cx) -
                       T(observed_x);
        residuals[1] = T(fy) * rotated[1] / rotated[2] + T(cy) -
                       T(observed_y);
        return true;
    }

    static ceres::CostFunction* Create(const Eigen::Vector2d& observation,
                                       const CameraIntrinsics& intrinsics,
                                       double point_scale) {
        return new ceres::AutoDiffCostFunction<ReprojectionError, 2, 6, 3>(
            new ReprojectionError(observation, intrinsics, point_scale));
    }

    double observed_x = 0.0;
    double observed_y = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double point_scale = 1.0;
};

}  // namespace
#endif

#ifndef SDSLAM_WITH_CERES
namespace {

constexpr double kStep = 1e-6;

bool projectPoint(const SE3& pose, const Eigen::Vector3d& point,
                  const CameraIntrinsics& intrinsics,
                  Eigen::Vector2d* uv) {
    const Eigen::Vector3d camera_point =
        pose.linear() * point + pose.translation();
    if (camera_point.z() <= 1e-8) {
        return false;
    }
    *uv = Eigen::Vector2d(
        intrinsics.fx * camera_point.x() / camera_point.z() + intrinsics.cx,
        intrinsics.fy * camera_point.y() / camera_point.z() + intrinsics.cy);
    return true;
}

double huberCost(const Eigen::Vector2d& residual, double delta) {
    const double squared = residual.squaredNorm();
    if (delta <= 0.0 || squared <= delta * delta) {
        return squared;
    }
    return 2.0 * delta * std::sqrt(squared) - delta * delta;
}

// 没有 Ceres 时的 Eigen 兜底实现：数值雅可比 + 稀疏 LM。
// 只用于中小规模问题；点数或观测数过大时返回 nullopt。
std::optional<BAStats> runEigenBA(BAProblem* problem,
                                  const BackendParams& params,
                                  const CameraIntrinsics& intrinsics) {
    if (!problem || problem->poses.empty() || problem->points.empty() ||
        problem->observations.empty()) {
        return std::nullopt;
    }
    if (problem->observations.size() > 20000 || problem->points.size() > 6000) {
        return std::nullopt;
    }

    const int pose_count = static_cast<int>(problem->poses.size());
    const int point_count = static_cast<int>(problem->points.size());
    const int anchor_keyframe = problem->observations.front().keyframe;
    const int anchor_point = problem->observations.front().point;
    if (anchor_keyframe < 0 || anchor_keyframe >= pose_count ||
        anchor_point < 0 || anchor_point >= point_count) {
        return std::nullopt;
    }

    // 固定一组位姿和地标，确定单目尺度与世界坐标系。
    std::vector<int> pose_offset(pose_count, -1);
    std::vector<int> point_offset(point_count, -1);
    int dimension = 0;
    for (int i = 0; i < pose_count; ++i) {
        if (i == anchor_keyframe) {
            continue;
        }
        pose_offset[i] = dimension;
        dimension += 6;
    }
    for (int i = 0; i < point_count; ++i) {
        if (i == anchor_point) {
            continue;
        }
        point_offset[i] = dimension;
        dimension += 3;
    }
    if (dimension == 0) {
        return std::nullopt;
    }

    std::vector<SE3> poses = problem->poses;
    std::vector<Eigen::Vector3d> points = problem->points;

    const auto totalCost = [&](const std::vector<SE3>& candidate_poses,
                               const std::vector<Eigen::Vector3d>&
                                   candidate_points) {
        double cost = 0.0;
        for (const auto& observation : problem->observations) {
            if (observation.keyframe < 0 ||
                observation.keyframe >= pose_count || observation.point < 0 ||
                observation.point >= point_count) {
                continue;
            }
            const Eigen::Vector3d point =
                candidate_points[observation.point] *
                observation.point_scale;
            Eigen::Vector2d uv;
            if (!projectPoint(candidate_poses[observation.keyframe], point,
                              intrinsics, &uv)) {
                cost += 1e6;
                continue;
            }
            cost += huberCost(uv - observation.uv, params.huber_delta);
        }
        return cost;
    };

    BAStats stats;
    stats.keyframes = pose_count;
    stats.points = point_count;
    stats.observations = static_cast<int>(problem->observations.size());
    stats.initial_cost = totalCost(poses, points);
    double current_cost = stats.initial_cost;
    double lambda = 1e-4;

    for (int iteration = 0; iteration < params.max_iterations; ++iteration) {
        std::vector<Eigen::Triplet<double>> triplets;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimension);

        for (const auto& observation : problem->observations) {
            if (observation.keyframe < 0 ||
                observation.keyframe >= pose_count || observation.point < 0 ||
                observation.point >= point_count) {
                continue;
            }
            const Eigen::Vector3d point =
                points[observation.point] * observation.point_scale;
            Eigen::Vector2d uv;
            if (!projectPoint(poses[observation.keyframe], point, intrinsics,
                              &uv)) {
                continue;
            }
            const Eigen::Vector2d residual = uv - observation.uv;
            const double residual_norm = residual.norm();
            double weight = 1.0;
            if (params.huber_delta > 0.0 &&
                residual_norm > params.huber_delta) {
                weight = params.huber_delta / residual_norm;
            }

            Eigen::Matrix<double, 2, 6> jacobian_pose =
                Eigen::Matrix<double, 2, 6>::Zero();
            Eigen::Matrix<double, 2, 3> jacobian_point =
                Eigen::Matrix<double, 2, 3>::Zero();

            for (int k = 0; k < 6; ++k) {
                Eigen::Matrix<double, 6, 1> delta =
                    Eigen::Matrix<double, 6, 1>::Zero();
                delta[k] = kStep;
                Eigen::Vector2d plus;
                Eigen::Vector2d minus;
                if (projectPoint(expSE3(delta) * poses[observation.keyframe],
                                 point, intrinsics, &plus) &&
                    projectPoint(expSE3(-delta) * poses[observation.keyframe],
                                 point, intrinsics, &minus)) {
                    jacobian_pose.col(k) =
                        (plus - minus) / (2.0 * kStep);
                }
            }
            for (int k = 0; k < 3; ++k) {
                Eigen::Vector3d delta = Eigen::Vector3d::Zero();
                delta[k] = kStep;
                Eigen::Vector2d plus;
                Eigen::Vector2d minus;
                if (projectPoint(poses[observation.keyframe], point + delta,
                                 intrinsics, &plus) &&
                    projectPoint(poses[observation.keyframe], point - delta,
                                 intrinsics, &minus)) {
                    jacobian_point.col(k) =
                        // 差分变量为已缩放的点；未知量仍在宿主的归一化世界系。
                        observation.point_scale * (plus - minus) / (2.0 * kStep);
                }
            }

            const int pose_start = pose_offset[observation.keyframe];
            const int point_start = point_offset[observation.point];
            auto addBlock = [&](int row, int col, const auto& block) {
                for (int i = 0; i < block.rows(); ++i) {
                    for (int j = 0; j < block.cols(); ++j) {
                        const double value = weight * block(i, j);
                        if (std::abs(value) > 1e-15) {
                            triplets.emplace_back(row + i, col + j, value);
                        }
                    }
                }
            };

            if (pose_start >= 0 && point_start >= 0) {
                addBlock(pose_start, pose_start,
                         jacobian_pose.transpose() * jacobian_pose);
                addBlock(pose_start, point_start,
                         jacobian_pose.transpose() * jacobian_point);
                addBlock(point_start, pose_start,
                         jacobian_point.transpose() * jacobian_pose);
                addBlock(point_start, point_start,
                         jacobian_point.transpose() * jacobian_point);
            } else if (pose_start >= 0) {
                addBlock(pose_start, pose_start,
                         jacobian_pose.transpose() * jacobian_pose);
            } else if (point_start >= 0) {
                addBlock(point_start, point_start,
                         jacobian_point.transpose() * jacobian_point);
            }

            if (pose_start >= 0) {
                gradient.segment<6>(pose_start) +=
                    weight * jacobian_pose.transpose() * residual;
            }
            if (point_start >= 0) {
                gradient.segment<3>(point_start) +=
                    weight * jacobian_point.transpose() * residual;
            }
        }

        Eigen::SparseMatrix<double> hessian(dimension, dimension);
        hessian.setFromTriplets(triplets.begin(), triplets.end());
        const Eigen::VectorXd diagonal = hessian.diagonal();
        std::vector<Eigen::Triplet<double>> damping_triplets;
        damping_triplets.reserve(dimension);
        for (int i = 0; i < dimension; ++i) {
            damping_triplets.emplace_back(
                i, i, lambda * std::max(diagonal(i), 1e-6));
        }
        Eigen::SparseMatrix<double> damping(dimension, dimension);
        damping.setFromTriplets(damping_triplets.begin(),
                                damping_triplets.end());

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(hessian + damping);
        if (solver.info() != Eigen::Success) {
            lambda *= 10.0;
            continue;
        }
        const Eigen::VectorXd step = solver.solve(-gradient);
        if (solver.info() != Eigen::Success || !step.allFinite()) {
            lambda *= 10.0;
            continue;
        }

        std::vector<SE3> candidate_poses = poses;
        std::vector<Eigen::Vector3d> candidate_points = points;
        for (int i = 0; i < pose_count; ++i) {
            if (pose_offset[i] >= 0) {
                candidate_poses[i] =
                    expSE3(step.segment<6>(pose_offset[i])) * poses[i];
            }
        }
        for (int i = 0; i < point_count; ++i) {
            if (point_offset[i] >= 0) {
                candidate_points[i] += step.segment<3>(point_offset[i]);
            }
        }

        const double candidate_cost =
            totalCost(candidate_poses, candidate_points);
        if (candidate_cost < current_cost) {
            poses = std::move(candidate_poses);
            points = std::move(candidate_points);
            current_cost = candidate_cost;
            lambda = std::max(1e-9, lambda / 10.0);
        } else {
            lambda *= 10.0;
        }
        if (step.norm() < 1e-8) {
            break;
        }
    }

    problem->poses = std::move(poses);
    problem->points = std::move(points);
    stats.final_cost = current_cost;
    return stats;
}

}  // namespace
#endif

std::optional<BAStats> runGlobalBA(BAProblem* problem,
                                   const BackendParams& params,
                                   const CameraIntrinsics& intrinsics) {
#ifdef SDSLAM_WITH_CERES
    if (!problem || problem->poses.empty() || problem->points.empty() ||
        problem->observations.empty()) {
        return std::nullopt;
    }

    const size_t pose_count = problem->poses.size();
    const size_t point_count = problem->points.size();
    std::vector<std::array<double, 6>> pose_parameters(pose_count);
    std::vector<std::array<double, 3>> point_parameters(point_count);

    for (size_t i = 0; i < pose_count; ++i) {
        const Eigen::Vector3d rotation =
            logSO3(problem->poses[i].rotation());
        pose_parameters[i][0] = rotation.x();
        pose_parameters[i][1] = rotation.y();
        pose_parameters[i][2] = rotation.z();
        pose_parameters[i][3] = problem->poses[i].translation().x();
        pose_parameters[i][4] = problem->poses[i].translation().y();
        pose_parameters[i][5] = problem->poses[i].translation().z();
    }
    for (size_t i = 0; i < point_count; ++i) {
        point_parameters[i][0] = problem->points[i].x();
        point_parameters[i][1] = problem->points[i].y();
        point_parameters[i][2] = problem->points[i].z();
    }

    ceres::Problem ceres_problem;
    ceres::LossFunction* loss = new ceres::HuberLoss(params.huber_delta);
    int anchor_keyframe = -1;
    int anchor_point = -1;
    for (const auto& observation : problem->observations) {
        if (observation.keyframe < 0 ||
            observation.keyframe >= static_cast<int>(pose_count) ||
            observation.point < 0 ||
            observation.point >= static_cast<int>(point_count)) {
            continue;
        }
        ceres_problem.AddResidualBlock(
            ReprojectionError::Create(observation.uv, intrinsics,
                                      observation.point_scale),
            loss, pose_parameters[observation.keyframe].data(),
            point_parameters[observation.point].data());
        if (anchor_keyframe < 0) {
            anchor_keyframe = observation.keyframe;
            anchor_point = observation.point;
        }
    }
    if (ceres_problem.NumResidualBlocks() < 6 || anchor_keyframe < 0) {
        return std::nullopt;
    }

    // 固定一组实际参与优化的位姿和点，消除单目尺度与整体平移的规范自由度。
    // 选第一组观测而不是下标 0，避免该参数块根本没有残差时无法固定。
    ceres_problem.SetParameterBlockConstant(
        pose_parameters[anchor_keyframe].data());
    ceres_problem.SetParameterBlockConstant(
        point_parameters[anchor_point].data());

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_SCHUR;
    options.max_num_iterations = params.max_iterations;
    options.num_threads = 4;
    options.minimizer_progress_to_stdout = false;
    options.logging_type = ceres::SILENT;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &ceres_problem, &summary);
    if (!summary.IsSolutionUsable()) {
        return std::nullopt;
    }

    BAStats stats;
    stats.keyframes = static_cast<int>(pose_count);
    stats.points = static_cast<int>(point_count);
    stats.observations = ceres_problem.NumResidualBlocks();
    stats.initial_cost = summary.initial_cost;
    stats.final_cost = summary.final_cost;

    for (size_t i = 0; i < pose_count; ++i) {
        const Eigen::Vector3d rotation(pose_parameters[i][0],
                                       pose_parameters[i][1],
                                       pose_parameters[i][2]);
        SE3 pose = SE3::Identity();
        pose.linear() = expSO3(rotation);
        pose.translation() = Eigen::Vector3d(pose_parameters[i][3],
                                             pose_parameters[i][4],
                                             pose_parameters[i][5]);
        problem->poses[i] = pose;
    }
    return stats;
#else
    return runEigenBA(problem, params, intrinsics);
#endif
}

}  // namespace sdslam
