#include "sdslam/mapping/depth_filter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sdslam {
namespace {

constexpr double kMaxBetaConcentration = 1e6;
constexpr double kLogTwoPi = 1.8378770664093453;

// 确保标准差平方仍是有限正数，避免零方差或溢出进入概率计算。
bool validSigma(double sigma) {
    return std::isfinite(sigma) && sigma > 0.0 &&
           std::isfinite(sigma * sigma) && sigma * sigma > 0.0;
}

}  // namespace

DepthFilter::DepthFilter(const DepthFilterOptions& options) : options_(options) {
    if (!std::isfinite(options.rho_min) || !std::isfinite(options.rho_max) ||
        options.rho_min <= 0.0 || options.rho_max <= options.rho_min ||
        !validSigma(options.min_sigma) || !validSigma(options.convergence_sigma) ||
        options.convergence_sigma < options.min_sigma ||
        !std::isfinite(options.initial_alpha) || options.initial_alpha <= 0.0 ||
        !std::isfinite(options.initial_beta) || options.initial_beta <= 0.0 ||
        options.initial_alpha + options.initial_beta > kMaxBetaConcentration ||
        !std::isfinite(options.convergence_inlier_probability) ||
        options.convergence_inlier_probability <= 0.0 || options.convergence_inlier_probability >= 1.0 ||
        !std::isfinite(options.invalidation_inlier_probability) ||
        options.invalidation_inlier_probability <= 0.0 ||
        options.invalidation_inlier_probability >= options.convergence_inlier_probability ||
        options.min_inlier_observations == 0 || options.min_observations_before_invalidation == 0) {
        throw std::invalid_argument("深度滤波参数非法：检查 rho 区间、标准差、Beta 先验和概率门限");
    }
}

bool DepthFilter::initialize(double rho, double sigma) {
    if (!std::isfinite(rho) || rho < options_.rho_min || rho > options_.rho_max || !validSigma(sigma)) {
        return false;
    }
    mean_ = rho;
    variance_ = std::pow(std::max(sigma, options_.min_sigma), 2);
    alpha_ = options_.initial_alpha;
    beta_ = options_.initial_beta;
    observations_ = 0;
    inlier_observations_ = 0;
    last_observation_id_ = 0;
    initialized_ = true;
    valid_ = 2;
    return true;
}

bool DepthFilter::reanchor(double rho, double sigma) {
    if (!initialized_ || valid_ == 0 || !std::isfinite(rho) ||
        rho < options_.rho_min || rho > options_.rho_max || !validSigma(sigma)) return false;
    mean_ = rho;
    variance_ = std::pow(std::max(sigma, options_.min_sigma), 2);
    if (std::sqrt(variance_) > options_.convergence_sigma) valid_ = 2;
    return true;
}

bool DepthFilter::reopen(double sigma) {
    if (!initialized_ || valid_ == 0 || !validSigma(sigma)) return false;
    variance_ = std::max(variance_, sigma * sigma);
    if (std::sqrt(variance_) <= options_.convergence_sigma) return false;
    valid_ = 2;
    return true;
}

DepthFilterUpdateResult DepthFilter::update(const DepthObservation& observation,
                                           std::uint64_t observation_id) {
    if (!initialized_) return {DepthFilterUpdateStatus::kNotInitialized, 0.0};
    if (valid_ == 0) return {DepthFilterUpdateStatus::kInactive, 0.0};
    if (observation.status != DepthObservationStatus::kSuccess ||
        !std::isfinite(observation.rho) || observation.rho < options_.rho_min ||
        observation.rho > options_.rho_max || !validSigma(observation.sigma)) {
        return {DepthFilterUpdateStatus::kInvalidObservation, 0.0};
    }
    if (observations_ > 0 && observation_id <= last_observation_id_) {
        return {DepthFilterUpdateStatus::kDuplicateOrOutOfOrder, 0.0};
    }
    if (observations_ == std::numeric_limits<std::uint64_t>::max()) {
        return {DepthFilterUpdateStatus::kNumericalFailure, 0.0};
    }
    const double measurement_sigma = std::max(observation.sigma, options_.min_sigma);
    const double tau2 = measurement_sigma * measurement_sigma;
    const double sum_variance = variance_ + tau2;
    if (!std::isfinite(sum_variance)) return {DepthFilterUpdateStatus::kNumericalFailure, 0.0};
    const double delta = observation.rho - mean_;
    const double total = alpha_ + beta_;
    // p(z|rho,pi)=pi*N(z;rho,tau²)+(1-pi)/D。
    // 对数域计算分支权重，极端离群值可自然得到 w=0，不发生 0/0。
    const double normalized_delta = delta / std::sqrt(sum_variance);
    const double log_inlier = std::log(alpha_) - std::log(total) -
        0.5 * (kLogTwoPi + std::log(sum_variance) + normalized_delta * normalized_delta);
    const double log_outlier = std::log(beta_) - std::log(total) -
        std::log(options_.rho_max - options_.rho_min);
    const double log_odds = log_inlier - log_outlier;
    const double exponential = std::exp(-std::abs(log_odds));
    const double weight = log_odds >= 0.0 ? 1.0 / (1.0 + exponential)
                                          : exponential / (1.0 + exponential);

    const double gain = variance_ / sum_variance;
    const double fused_mean = mean_ + gain * delta;
    const double fused_variance = variance_ * (tau2 / sum_variance);
    const double next_mean = weight * fused_mean + (1.0 - weight) * mean_;
    // 稳定的混合方差公式，不用 E[x²]-E[x]² 相减，避免窄分布的消减误差。
    const double shift = fused_mean - mean_;
    const double between = (weight == 0.0 || weight == 1.0)
                               ? 0.0 : weight * (1.0 - weight) * shift * shift;
    const double next_variance = std::max(options_.min_sigma * options_.min_sigma,
        weight * fused_variance + (1.0 - weight) * variance_ + between);

    // Beta 后验是 w*Beta(a+1,b)+(1-w)*Beta(a,b+1)，同样进行矩匹配。
    const double probability_in = (alpha_ + 1.0) / (total + 1.0);
    const double probability_out = alpha_ / (total + 1.0);
    const double probability = weight * probability_in + (1.0 - weight) * probability_out;
    const double probability_shift = probability_in - probability_out;
    const double probability_variance =
        (weight * probability_in * (1.0 - probability_in) +
         (1.0 - weight) * probability_out * (1.0 - probability_out)) / (total + 2.0) +
        weight * (1.0 - weight) * probability_shift * probability_shift;
    const double concentration = probability * (1.0 - probability) / probability_variance - 1.0;
    const double bounded_concentration = std::min(concentration, kMaxBetaConcentration);
    const double next_alpha = probability * bounded_concentration;
    const double next_beta = (1.0 - probability) * bounded_concentration;
    if (!std::isfinite(weight) || !std::isfinite(next_mean) || !std::isfinite(next_variance) ||
        next_mean < options_.rho_min || next_mean > options_.rho_max || next_variance <= 0.0 ||
        !std::isfinite(concentration) || concentration <= 0.0 ||
        !std::isfinite(next_alpha) || !std::isfinite(next_beta) || next_alpha <= 0.0 || next_beta <= 0.0) {
        return {DepthFilterUpdateStatus::kNumericalFailure, 0.0};
    }

    // 全部计算有效后才提交状态，失败更新不会留下部分写入。
    mean_ = next_mean;
    variance_ = next_variance;
    alpha_ = next_alpha;
    beta_ = next_beta;
    ++observations_;
    if (weight >= 0.5) ++inlier_observations_;
    last_observation_id_ = observation_id;
    valid_ = 2;
    if (observations_ >= options_.min_observations_before_invalidation &&
        probability < options_.invalidation_inlier_probability) {
        valid_ = 0;
    } else if (inlier_observations_ >= options_.min_inlier_observations &&
               probability >= options_.convergence_inlier_probability &&
               std::sqrt(variance_) <= options_.convergence_sigma) {
        valid_ = 1;
    }
    return {DepthFilterUpdateStatus::kUpdated, weight};
}

DepthFilterState DepthFilter::state() const {
    DepthFilterState result;
    result.rho = mean_;
    result.sigma = std::sqrt(variance_);
    result.alpha = alpha_;
    result.beta = beta_;
    result.inlier_probability = initialized_ ? alpha_ / (alpha_ + beta_) : 0.0;
    result.observations = observations_;
    result.inlier_observations = inlier_observations_;
    result.valid = valid_;
    return result;
}

}  // namespace sdslam
