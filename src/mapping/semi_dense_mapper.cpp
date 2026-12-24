#include "sdslam/mapping/semi_dense_mapper.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <future>
#include <chrono>
#include <unordered_set>
#include <vector>
#include <opencv2/imgproc.hpp>
#include "geometry_validation.h"

namespace sdslam {

namespace {

// 逐 seed 的极线搜索彼此独立，是建图的主要耗时（性能剖析中约占 mapping 时间的 94%）。
// 默认用最多 8 个线程并行处理（worker_threads=0），可用 SDSLAM_MAPPING_THREADS 覆盖。
// 每个线程只写分配给自己的观测，线程结束后再统一融合。
int positiveEnvInt(const char* name) {
#ifdef _MSC_VER
    char* raw = nullptr;
    std::size_t size = 0;
    const bool found = _dupenv_s(&raw, &size, name) == 0 && raw != nullptr;
    const int parsed = found ? [&]() {
        char* end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        return end != raw && value > 0 ? static_cast<int>(std::min<long>(value, 64)) : 0;
    }() : 0;
    std::free(raw);
    return parsed;
#else
    const char* raw = std::getenv(name);
    if (!raw) return 0;
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    return end != raw && value > 0 ? static_cast<int>(std::min<long>(value, 64)) : 0;
#endif
}

int mappingThreadCount(int requested) {
    if (requested > 0) return std::min(requested, 64);
    static const int configured = []() {
        const int from_env = positiveEnvInt("SDSLAM_MAPPING_THREADS");
        if (from_env > 0) return from_env;
        const unsigned hardware = std::thread::hardware_concurrency();
        return static_cast<int>(std::min<unsigned>(hardware ? hardware : 1u, 8u));
    }();
    return configured;
}

}  // namespace

SemiDenseMapperOptions mapperOptionsFromParams(const MappingParams& params) {
    SemiDenseMapperOptions o;
    o.search.zncc_window = params.zncc_window;
    o.search.max_search_length_pixels = 256.0;
    o.observation.sigma_pixel = params.sigma_pixel;
    o.filter.rho_min = params.rho_min;
    o.filter.rho_max = params.rho_max;
    o.filter.convergence_sigma = params.convergence_sigma;
    o.policy.translation_ratio = params.keyframe_translation_ratio;
    o.policy.rotation_degrees = params.keyframe_rotation_deg;
    o.creation.propagation.convergence_sigma = params.convergence_sigma;
    return o;
}

SemiDenseMapper::SemiDenseMapper(const CameraIntrinsics& camera, const MappingParams& params)
    : SemiDenseMapper(camera, mapperOptionsFromParams(params)) {}

KeyframePtr SemiDenseMapper::initialize(const Frame& frame, const SE3& pose) {
    return initialize(frame, sim3FromSE3(pose));
}

SemiDenseMapper::SemiDenseMapper(const CameraIntrinsics& camera,
                               const SemiDenseMapperOptions& options)
    : camera_(camera), options_(options) {
    DepthFilter check(options.filter);
    if (!mapping_detail::validCamera(camera) || options.max_seeds == 0 ||
        options.seed_spacing < 1 || options.seed_spacing > 100 ||
        !std::isfinite(options.gradient_threshold) || options.gradient_threshold <= 0.0 ||
        !std::isfinite(options.min_observation_translation) || options.min_observation_translation <= 0.0 ||
        options.creation.pyramid_levels < 1 || options.creation.pyramid_levels > 8 ||
        options.creation.min_converged_depths == 0 ||
        camera.width < (1 << (options.creation.pyramid_levels - 1)) ||
        camera.height < (1 << (options.creation.pyramid_levels - 1))) {
        throw std::invalid_argument("非法建图参数或未去畸变的相机内参");
    }
    // 复用底层算法的完整校验。零基线会被正常拒绝，但不能是非法输入。
    cv::Mat probe(camera.height, camera.width, CV_8U, cv::Scalar(0));
    const Eigen::Vector2d pixel(camera.width / 2.0, camera.height / 2.0);
    if (searchEpipolar(probe, probe, pixel, camera, camera, Sim3{},
                      options.filter.rho_min, options.filter.rho_max, options.search).status ==
            EpipolarSearchStatus::kInvalidInput ||
        estimateDepthObservation(pixel, pixel, camera, camera, Sim3{}, options.observation).status ==
            DepthObservationStatus::kInvalidInput) throw std::invalid_argument("非法搜索或观测参数");
    Keyframe dummy;
    dummy.depth = {camera.width, camera.height, cv::Mat::zeros(probe.size(), CV_32F),
                   cv::Mat::zeros(probe.size(), CV_32F), probe};
    if (decideKeyframe(dummy, Sim3{}, options.policy.min_frame_interval, std::nullopt,
                      options.policy).status == KeyframeDecisionStatus::kInvalidInput ||
        propagateDepth(dummy.depth, camera, camera, Sim3{}, options.creation.propagation).status ==
            DepthPropagationStatus::kInvalidInput) throw std::invalid_argument("非法关键帧或传播参数");
}

void SemiDenseMapper::validateFrame(const Frame& frame, const Sim3& pose) const {
    if (!std::isfinite(frame.timestamp) || !mapping_detail::validTransform(pose) ||
        frame.gray.type() != CV_8UC1 || frame.gray.cols != camera_.width ||
        frame.gray.rows != camera_.height) throw std::invalid_argument("帧、时间戳或位姿非法");
}

KeyframePtr SemiDenseMapper::initialize(const Frame& frame, const Sim3& pose) {
    validateFrame(frame, pose);
    if (reference_) throw std::logic_error("建图器已初始化；重建请创建新实例");
    reference_ = std::make_shared<Keyframe>();
    reference_->timestamp = frame.timestamp;
    reference_->T_wc = se3FromSim3(pose);
    reference_->scale = pose.scale;
    reference_->pyramid.push_back(frame.gray.clone());
    for (int i = 1; i < options_.creation.pyramid_levels; ++i) {
        cv::Mat level;
        cv::pyrDown(reference_->pyramid.back(), level);
        reference_->pyramid.push_back(level);
    }
    reference_->depth = {camera_.width, camera_.height,
        cv::Mat::zeros(frame.gray.size(), CV_32F), cv::Mat::zeros(frame.gray.size(), CV_32F),
        cv::Mat::zeros(frame.gray.size(), CV_8U)};
    last_timestamp_ = processed_timestamp_ = frame.timestamp;
    last_pose_ = pose;
    addSeeds();
    publish();
    return reference_;
}

void SemiDenseMapper::registerSeed(Seed& seed, std::uint64_t parent_record_id) {
    SeedRecord record;
    record.record_id = records_.size() + 1;
    record.seed_id = parent_record_id ? records_.at(parent_record_id - 1).seed_id : record.record_id;
    record.parent_record_id = parent_record_id;
    record.keyframe_index = keyframe_index_;
    record.x = seed.x; record.y = seed.y;
    seed.record_index = records_.size();
    records_.push_back(record);
}

SeedStatistics SemiDenseMapper::seedStatistics() const {
    SeedStatistics result;
    std::unordered_set<std::uint64_t> matched_ids;
    result.candidate_records = records_.size();
    for (const auto& record : records_) {
        if (record.parent_record_id) ++result.propagated_records;
        else ++result.unique_seeds;
        if (record.search_attempts) ++result.searched_records;
        if (record.successful_matches) {
            ++result.matched_records;
            matched_ids.insert(record.seed_id);
        }
        result.search_attempts += record.search_attempts;
        result.match_events += record.successful_matches;
        result.fusion_events += record.fused_observations;
        if (record.valid == 1) ++result.converged_records;
    }
    result.matched_unique_seeds = matched_ids.size();
    result.repeat_match_events = result.match_events - result.matched_unique_seeds;
    return result;
}

void SemiDenseMapper::addSeeds() {
    const cv::Mat& gray = reference_->pyramid.front();
    cv::Mat occupied = cv::Mat::zeros(gray.size(), CV_8U);
    for (const auto& seed : seeds_) occupied.at<unsigned char>(seed.y, seed.x) = 1;
    // 网格内选最强梯度；限制局部密度，不让一块高纹理占满全图预算。
    struct Candidate { int x, y; double score; };
    std::vector<Candidate> candidates;
    const int margin = options_.search.zncc_window / 2 + 2;
    const int step = options_.seed_spacing;
    for (int top = margin; top < gray.rows - margin; top += step) {
        for (int left = margin; left < gray.cols - margin; left += step) {
            Candidate best{0, 0, options_.gradient_threshold};
            for (int y = top; y < std::min(top + step, gray.rows - margin); ++y) {
                for (int x = left; x < std::min(left + step, gray.cols - margin); ++x) {
                    if (occupied.at<unsigned char>(y, x)) continue;
                    const double gx = 0.5 * (int(gray.at<unsigned char>(y, x + 1)) - gray.at<unsigned char>(y, x - 1));
                    const double gy = 0.5 * (int(gray.at<unsigned char>(y + 1, x)) - gray.at<unsigned char>(y - 1, x));
                    const double score = std::hypot(gx, gy);
                    if (score > best.score) best = {x, y, score};
                }
            }
            if (best.score > options_.gradient_threshold) candidates.push_back(best);
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });
    if (options_.balance_tiles) {
        // 将每个大网格内的候选按梯度降序编号，已传播种子先占配额。
        // 稳定排序让同一轮优先保留强梯度，空白网格的额度可被其它区域利用。
        const int cols = (gray.cols + 31) / 32;
        std::vector<int> load(cols * ((gray.rows+31)/32));
        const auto cell = [cols](int x, int y) { return (y/32)*cols+x/32; };
        for (const auto& seed : seeds_) ++load[cell(seed.x,seed.y)];
        for (auto& c : candidates) c.score = load[cell(c.x,c.y)]++;
        std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.score < b.score;
        });
    }
    for (const auto& c : candidates) {
        if (seeds_.size() >= options_.max_seeds) break;
        DepthFilter filter(options_.filter);
        // 区间中心和均匀分布标准差只是未知深度先验，绝不标记 valid=1。
        filter.initialize(0.5 * (options_.filter.rho_min + options_.filter.rho_max),
                          (options_.filter.rho_max - options_.filter.rho_min) / std::sqrt(12.0));
        seeds_.push_back({c.x, c.y, filter});
        registerSeed(seeds_.back(), 0);
    }
}

void SemiDenseMapper::publish() {
    auto& depth = reference_->depth;
    depth.rho.setTo(0); depth.sigma.setTo(0); depth.valid.setTo(0);
    stats_.seeds = seeds_.size();
    stats_.converged = 0;
    for (const auto& seed : seeds_) {
        const auto state = seed.filter.state();
        auto& record = records_.at(seed.record_index);
        record.rho = state.rho; record.sigma = state.sigma; record.valid = state.valid;
        if (!state.valid) continue;
        const float rho = static_cast<float>(state.rho), sigma = static_cast<float>(state.sigma);
        if (!std::isfinite(rho) || rho <= 0 || !std::isfinite(sigma) || sigma <= 0) continue;
        depth.rho.at<float>(seed.y, seed.x) = rho;
        depth.sigma.at<float>(seed.y, seed.x) = sigma;
        depth.valid.at<unsigned char>(seed.y, seed.x) = state.valid;
        if (state.valid == 1) ++stats_.converged;
    }
}

void SemiDenseMapper::updateDepth(const Frame& frame, const Sim3& pose) {
    validateFrame(frame, pose);
    if (!reference_) throw std::logic_error("请先显式 initialize，并把返回对象交给系统作为参考帧");
    if (frame.timestamp < last_timestamp_) throw std::invalid_argument("时间戳必须递增");
    if (frame.timestamp == last_timestamp_) {
        if ((pose.translation - last_pose_.translation).norm() > 1e-10 ||
            (pose.rotation - last_pose_.rotation).norm() > 1e-10 || pose.scale != last_pose_.scale)
            throw std::invalid_argument("同一时间戳不能提交不同位姿");
        stats_.duplicate = true;
        return;
    }
    if (!mapping_detail::validTransform(sim3FromSE3(reference_->T_wc, reference_->scale)))
        throw std::invalid_argument("参考关键帧的修正位姿非法");
    stats_ = {};
    ++sequence_;
    last_timestamp_ = frame.timestamp;
    last_pose_ = pose;
    // 每次读取后端最新参考位姿；绝不缓存长期世界点。
    const Sim3 relative = relativeSim3(sim3FromSE3(reference_->T_wc, reference_->scale), pose);
    // 比较参考坐标中的相机中心，不能比较随当前相机旋转而改变的 t 向量。
    const Eigen::Vector3d center = -relative.rotation.transpose() * relative.translation / relative.scale;
    const Eigen::Vector3d previous_center = -last_observation_relative_.rotation.transpose() *
        last_observation_relative_.translation / last_observation_relative_.scale;
    if (center.norm() < options_.min_observation_translation ||
        (have_observation_pose_ &&
         (center - previous_center).norm() < options_.min_observation_translation)) {
        stats_.insufficient_motion = true;
        publish();
        return;
    }
    // 只把只读几何与匹配分给工作线程，串行提交观测，避免计数器和滤波器竞争。
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    struct Measurement {
        EpipolarSearchStatus status;
        DepthObservation observation;
    };
    std::vector<Measurement> measurements(seeds_.size());
    const int workers = seeds_.size() < 128 ? 1 : mappingThreadCount(options_.worker_threads);
    const auto search = [&](int worker) {
        // 交错分配，避免宽先验种子集中到同一个线程。
        for (size_t i = worker; i < seeds_.size(); i += workers) {
            const auto& seed = seeds_[i];
            const auto state = seed.filter.state();
            if (!state.valid) continue;
            double lower = options_.filter.rho_min, upper = options_.filter.rho_max;
            if (state.valid == 1) {
                // 保留搜索宽度以估计唯一性；过窄区间会退化为“自证”匹配。
                const double radius = std::max(3.0 * state.sigma, 0.05);
                lower = std::max(lower, state.rho - radius);
                upper = std::min(upper, state.rho + radius);
            }
            const Eigen::Vector2d pixel(seed.x, seed.y);
            const auto match = searchEpipolar(reference_->pyramid.front(), frame.gray, pixel,
                                              camera_, camera_, relative, lower, upper, options_.search);
            measurements[i].status = match.status;
            if (match.status == EpipolarSearchStatus::kSuccess) {
                if (options_.reverse_check && state.valid == 2) {
                    const auto back = searchEpipolar(frame.gray, reference_->pyramid.front(),
                        match.pixel_current, camera_, camera_, relative.inverse(),
                        options_.filter.rho_min, options_.filter.rho_max, options_.search);
                    if (back.status != EpipolarSearchStatus::kSuccess ||
                        (back.pixel_current - pixel).norm() > 1.0) {
                        measurements[i].status = EpipolarSearchStatus::kAmbiguousMatch;
                        continue;
                    }
                }
                measurements[i].observation = estimateDepthObservation(
                    pixel, match.pixel_current, camera_, camera_, relative, options_.observation);
            }
        }
    };
    std::vector<std::future<void>> tasks;
    for (int w = 1; w < workers; ++w)
        tasks.push_back(std::async(std::launch::async, search, w));
    search(0);
    for (auto& task : tasks) task.get();
    const auto searched = Clock::now();
    stats_.search_ms = std::chrono::duration<double, std::milli>(searched-begin).count();
    for (size_t i = 0; i < seeds_.size(); ++i) {
        auto& seed = seeds_[i];
        const auto state = seed.filter.state();
        if (!state.valid) continue;
        const auto& match = measurements[i];
        auto& record = records_.at(seed.record_index);
        ++record.search_attempts;
        // 对应 LSD-SLAM 对失败观测增大不确定度的处理：已收敛深度若连续匹配
        // 失败，说明参考深度可能已过时或错误，重新打开以便宽区间搜索。
        const auto note_failure = [&]() {
            if (state.valid != 1) return;
            if (++seed.failed_observations < 12) return;
            const double reopen_sigma = std::max(
                {3.0 * state.sigma, 0.05 * state.rho,
                 2.0 * options_.filter.convergence_sigma});
            if (seed.filter.reopen(reopen_sigma)) ++stats_.reopened;
            seed.failed_observations = 0;
        };
        if (match.status != EpipolarSearchStatus::kSuccess) {
            ++stats_.search_rejected;
            if (match.status == EpipolarSearchStatus::kNoMatch ||
                match.status == EpipolarSearchStatus::kAmbiguousMatch ||
                match.status == EpipolarSearchStatus::kBoundaryMatch)
                note_failure();
            continue;
        }
        ++stats_.matched;
        ++record.successful_matches;
        const auto& observation = match.observation;
        if (observation.status != DepthObservationStatus::kSuccess) {
            ++stats_.observation_rejected;
            note_failure();
            continue;
        }
        if (seed.filter.update(observation, sequence_).status == DepthFilterUpdateStatus::kUpdated) {
            ++stats_.fused;
            ++record.fused_observations;
            seed.failed_observations = 0;
        } else {
            note_failure();
        }
    }
    stats_.filter_ms = std::chrono::duration<double, std::milli>(Clock::now()-searched).count();
    if (stats_.fused > 0) { last_observation_relative_ = relative; have_observation_pose_ = true; }
    publish();
}

KeyframePtr SemiDenseMapper::maybeCreate(const Frame& frame, const Sim3& pose) {
    if (processed_timestamp_ == frame.timestamp) return nullptr;
    processed_timestamp_ = frame.timestamp;
    // 对应 LSD-SLAM 的 pointUsage：参考帧收敛点中仍落在当前视野内的比例。
    // 视角快速变化时即使平移不足，也应在参考深度大量离开画面前切换关键帧。
    const Sim3 check_relative = relativeSim3(
        sim3FromSE3(reference_->T_wc, reference_->scale), pose);
    std::size_t converged_seeds = 0, visible_seeds = 0;
    for (const auto& seed : seeds_) {
        if (seed.filter.state().valid != 1) continue;
        ++converged_seeds;
        const double rho = seed.filter.state().rho;
        const Eigen::Vector3d ray((seed.x - camera_.cx) / camera_.fx,
                                  (seed.y - camera_.cy) / camera_.fy, 1.0);
        const Eigen::Vector3d q =
            check_relative.scale * (check_relative.rotation * ray) / rho +
            check_relative.translation;
        if (!q.allFinite() || q.z() <= 0.0) continue;
        const double u = camera_.fx * q.x() / q.z() + camera_.cx;
        const double v = camera_.fy * q.y() / q.z() + camera_.cy;
        if (u >= 0.0 && v >= 0.0 && u <= camera_.width - 1.0 &&
            v <= camera_.height - 1.0) ++visible_seeds;
    }
    std::optional<double> visible_fraction;
    if (converged_seeds > 0)
        visible_fraction = double(visible_seeds) / double(converged_seeds);
    if (decideKeyframe(*reference_, pose, sequence_ - reference_sequence_, visible_fraction,
                      options_.policy).status != KeyframeDecisionStatus::kCreate) return nullptr;
    const auto start = std::chrono::steady_clock::now();
    auto created = createPropagatedKeyframe(frame, pose, *reference_, camera_, camera_, options_.creation);
    stats_.propagation_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    if (!created.keyframe) return nullptr;
    cv::Mat indices(camera_.height, camera_.width, CV_32S, cv::Scalar(-1));
    for (std::size_t i = 0; i < seeds_.size(); ++i)
        indices.at<int>(seeds_[i].y, seeds_[i].x) = static_cast<int>(i);
    std::vector<Seed> transferred;
    for (int y = 0; y < camera_.height; ++y) for (int x = 0; x < camera_.width; ++x) {
        const auto source = created.source_pixels.at<cv::Vec2i>(y, x);
        if (source[0] < 0) continue;
        const int index = indices.at<int>(source[1], source[0]);
        if (index < 0) continue;
        DepthFilter filter = seeds_[index].filter;
        if (filter.reanchor(created.keyframe->depth.rho.at<float>(y, x),
                            created.keyframe->depth.sigma.at<float>(y, x)))
            transferred.push_back({x, y, filter, seeds_[index].record_index});
    }
    const auto converged = std::count_if(transferred.begin(), transferred.end(), [](const Seed& s) {
        return s.filter.state().valid == 1;
    });
    if (static_cast<std::size_t>(converged) < options_.creation.min_converged_depths) return nullptr;
    reference_ = created.keyframe;
    ++keyframe_index_;
    // 只有切换真正成功才登记传播记录；每个新记录的局部观测计数从零开始。
    for (auto& seed : transferred) registerSeed(seed, records_.at(seed.record_index).record_id);
    seeds_ = std::move(transferred);
    reference_sequence_ = sequence_;
    have_observation_pose_ = false;
    addSeeds();
    publish();
    return reference_;
}

KeyframePtr SemiDenseMapper::integrate(const Frame& frame, const Sim3& pose) {
    updateDepth(frame, pose);
    return maybeCreate(frame, pose);
}

void SemiDenseMapper::update(const Frame& frame, const SE3& pose) {
    if (reference_ && std::abs(reference_->scale - 1.0) > 1e-12)
        throw std::logic_error("SE3 入口无法表达回环尺度，请使用显式 Sim3 integrate");
    updateDepth(frame, sim3FromSE3(pose));
}

KeyframePtr SemiDenseMapper::process(const Frame& frame, const SE3& pose, const Keyframe& reference) {
    if (&reference != reference_.get()) throw std::logic_error("系统参考帧未与建图器绑定");
    update(frame, pose);
    return maybeCreate(frame, sim3FromSE3(pose));
}

void SemiDenseMapper::update(const Frame& frame, const Sim3& pose) {
    updateDepth(frame, pose);
}

KeyframePtr SemiDenseMapper::process(const Frame& frame, const Sim3& pose,
                                     const Keyframe& reference) {
    if (&reference != reference_.get()) throw std::logic_error("系统参考帧未与建图器绑定");
    updateDepth(frame, pose);
    return maybeCreate(frame, pose);
}

}  // namespace sdslam
