#include "sdslam/backend/pose_graph.h"

#include <cmath>
#include <vector>

#include <Eigen/Sparse>

namespace sdslam {
namespace {

using Matrix7d = Eigen::Matrix<double, 7, 7>;
using Vector7d = Eigen::Matrix<double, 7, 1>;

constexpr double kStep = 1e-6;

double huberCost(const Vector7d& residual, double delta) {
    const double squared = residual.squaredNorm();
    if (delta <= 0.0 || squared <= delta * delta) {
        return squared;
    }
    return 2.0 * delta * std::sqrt(squared) - delta * delta;
}

}  // namespace

void Sim3PoseGraph::addNode(int id, const Sim3& pose) {
    const auto found = index_.find(id);
    if (found != index_.end()) {
        poses_[found->second] = pose;
        return;
    }
    index_[id] = poses_.size();
    ids_.push_back(id);
    poses_.push_back(pose);
}

void Sim3PoseGraph::addEdge(int from, int to, const Sim3& measurement,
                            double weight) {
    if (index_.find(from) == index_.end() ||
        index_.find(to) == index_.end() || from == to) {
        return;
    }
    edges_.push_back(Edge{from, to, measurement, weight});
}

Eigen::Matrix<double, 7, 1> Sim3PoseGraph::residual(
    const Sim3& from, const Sim3& to, const Sim3& measurement) const {
    // 预测的相对位姿把 from 相机系点变换到 to 相机系。
    const Sim3 predicted = to.inverse() * from;
    const Sim3 error = measurement.inverse() * predicted;
    return error.log();
}

double Sim3PoseGraph::totalCost(double huber_delta) const {
    double cost = 0.0;
    for (const Edge& edge : edges_) {
        const Sim3& from = poses_[index_.at(edge.from)];
        const Sim3& to = poses_[index_.at(edge.to)];
        cost += edge.weight * huberCost(residual(from, to, edge.measurement),
                                        huber_delta);
    }
    return cost;
}

Sim3PoseGraph::Result Sim3PoseGraph::optimize(int max_iterations,
                                              double huber_delta) {
    Result result;
    if (poses_.size() < 2 || edges_.empty()) {
        result.converged = true;
        return result;
    }

    const size_t node_count = poses_.size();
    std::vector<int> offset(node_count, -1);
    int dimension = 0;
    // 第 0 个节点固定，其余每个节点 7 个自由度。
    for (size_t i = 1; i < node_count; ++i) {
        offset[i] = dimension;
        dimension += 7;
    }
    if (dimension == 0) {
        result.converged = true;
        return result;
    }

    result.initial_cost = totalCost(huber_delta);
    double current_cost = result.initial_cost;
    double lambda = 1e-4;

    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        std::vector<Eigen::Triplet<double>> triplets;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimension);

        for (const Edge& edge : edges_) {
            const size_t from_index = index_.at(edge.from);
            const size_t to_index = index_.at(edge.to);
            const Sim3& from = poses_[from_index];
            const Sim3& to = poses_[to_index];
            const Vector7d residual_now =
                residual(from, to, edge.measurement);

            double robust_weight = 1.0;
            const double norm = residual_now.norm();
            if (huber_delta > 0.0 && norm > huber_delta) {
                robust_weight = huber_delta / norm;
            }
            robust_weight *= edge.weight;
            if (robust_weight <= 0.0) {
                continue;
            }

            Matrix7d jacobian_from = Matrix7d::Zero();
            Matrix7d jacobian_to = Matrix7d::Zero();

            if (offset[from_index] >= 0) {
                for (int k = 0; k < 7; ++k) {
                    Vector7d step = Vector7d::Zero();
                    step[k] = kStep;
                    const Vector7d plus = residual(
                        Sim3::exp(step) * from, to, edge.measurement);
                    const Vector7d minus = residual(
                        Sim3::exp(-step) * from, to, edge.measurement);
                    jacobian_from.col(k) = (plus - minus) / (2.0 * kStep);
                }
            }
            if (offset[to_index] >= 0) {
                for (int k = 0; k < 7; ++k) {
                    Vector7d step = Vector7d::Zero();
                    step[k] = kStep;
                    const Vector7d plus = residual(
                        from, Sim3::exp(step) * to, edge.measurement);
                    const Vector7d minus = residual(
                        from, Sim3::exp(-step) * to, edge.measurement);
                    jacobian_to.col(k) = (plus - minus) / (2.0 * kStep);
                }
            }

            const int from_offset = offset[from_index];
            const int to_offset = offset[to_index];

            auto addBlock = [&triplets, robust_weight](
                                int row, int col, const Matrix7d& block) {
                for (int i = 0; i < 7; ++i) {
                    for (int j = 0; j < 7; ++j) {
                        const double value = robust_weight * block(i, j);
                        if (std::abs(value) > 1e-15) {
                            triplets.emplace_back(row + i, col + j, value);
                        }
                    }
                }
            };

            if (from_offset >= 0 && to_offset >= 0) {
                addBlock(from_offset, from_offset,
                         jacobian_from.transpose() * jacobian_from);
                addBlock(from_offset, to_offset,
                         jacobian_from.transpose() * jacobian_to);
                addBlock(to_offset, from_offset,
                         jacobian_to.transpose() * jacobian_from);
                addBlock(to_offset, to_offset,
                         jacobian_to.transpose() * jacobian_to);
            } else if (from_offset >= 0) {
                addBlock(from_offset, from_offset,
                         jacobian_from.transpose() * jacobian_from);
            } else if (to_offset >= 0) {
                addBlock(to_offset, to_offset,
                         jacobian_to.transpose() * jacobian_to);
            }

            if (from_offset >= 0) {
                gradient.segment<7>(from_offset) +=
                    robust_weight * jacobian_from.transpose() * residual_now;
            }
            if (to_offset >= 0) {
                gradient.segment<7>(to_offset) +=
                    robust_weight * jacobian_to.transpose() * residual_now;
            }
        }

        Eigen::SparseMatrix<double> hessian(dimension, dimension);
        hessian.setFromTriplets(triplets.begin(), triplets.end());
        const Eigen::VectorXd diagonal = hessian.diagonal();

        std::vector<Eigen::Triplet<double>> damping_triplets;
        damping_triplets.reserve(dimension);
        for (int i = 0; i < dimension; ++i) {
            const double value = lambda * std::max(diagonal(i), 1e-6);
            damping_triplets.emplace_back(i, i, value);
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

        std::vector<Sim3> candidate = poses_;
        for (size_t i = 1; i < node_count; ++i) {
            candidate[i] = Sim3::exp(step.segment<7>(offset[i])) * poses_[i];
        }

        double candidate_cost = 0.0;
        for (const Edge& edge : edges_) {
            const Sim3& from = candidate[index_.at(edge.from)];
            const Sim3& to = candidate[index_.at(edge.to)];
            candidate_cost += edge.weight * huberCost(
                residual(from, to, edge.measurement), huber_delta);
        }

        ++result.iterations;
        const double previous_cost = current_cost;
        if (candidate_cost < current_cost) {
            poses_ = std::move(candidate);
            current_cost = candidate_cost;
            lambda = std::max(1e-9, lambda / 10.0);
        } else {
            lambda *= 10.0;
        }

        if (step.norm() < 1e-8) {
            result.converged = true;
            break;
        }
        if (std::abs(current_cost - previous_cost) < 1e-12 &&
            step.norm() < 1e-6) {
            result.converged = true;
            break;
        }
    }

    result.final_cost = totalCost(huber_delta);
    return result;
}

Sim3 Sim3PoseGraph::pose(int id) const {
    const auto found = index_.find(id);
    if (found == index_.end()) {
        return Sim3::Identity();
    }
    return poses_[found->second];
}

bool Sim3PoseGraph::hasNode(int id) const {
    return index_.find(id) != index_.end();
}

}  // namespace sdslam
