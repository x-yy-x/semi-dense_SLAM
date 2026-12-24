#pragma once

#include "sdslam/core/config.h"
#include "sdslam/mapping/mapper.h"
#include "sdslam/mapping/depth_filter.h"
#include "sdslam/mapping/epipolar_search.h"
#include "sdslam/mapping/keyframe_manager.h"

namespace sdslam {

struct SemiDenseMapperOptions {
    std::size_t max_seeds = 2000;
    int seed_spacing = 3;
    double gradient_threshold = 10.0;
    double min_observation_translation = 0.002; // 参考相机局部长度单位。
    EpipolarSearchOptions search;
    DepthObservationOptions observation;
    DepthFilterOptions filter;
    KeyframePolicyOptions policy;
    KeyframeCreationOptions creation;
    // 逐 seed 极线搜索的并行线程数：0 = 自动（默认最多 8 个，可用 SDSLAM_MAPPING_THREADS 覆盖），
    // 1 = 串行。每个 seed 的结果与线程数无关，线程只改变调度。
    int worker_threads = 0;
    bool balance_tiles = false;  // 优先填补缺少种子的图像区域。
    bool reverse_check = false;  // 对未收敛种子核查反向匹配。
};

SemiDenseMapperOptions mapperOptionsFromParams(const MappingParams& params);

struct MappingStats {
    double search_ms = 0, filter_ms = 0, propagation_ms = 0; // 单帧墙钟耗时
    std::size_t seeds = 0, matched = 0, fused = 0, converged = 0;
    std::size_t search_rejected = 0, observation_rejected = 0, reopened = 0;
    bool duplicate = false, insufficient_motion = false;
};

// 每次在关键帧中建立候选记录即分配 record_id；传播保留 seed_id 并新增记录。
// seed_id 表示算法种子的延续，不保证不同 seed_id 对应不同物理空间点。
// 计数仅属于当前记录，不继承父记录计数；滤波历史仍由 DepthFilter 保留。
struct SeedRecord {
    std::uint64_t record_id = 0, seed_id = 0, parent_record_id = 0, keyframe_index = 0;
    int x = 0, y = 0;
    std::uint64_t search_attempts = 0, successful_matches = 0, fused_observations = 0;
    double rho = 0.0, sigma = 0.0;
    unsigned char valid = 0;
};

struct SeedStatistics {
    std::uint64_t candidate_records = 0, unique_seeds = 0, propagated_records = 0;
    std::uint64_t searched_records = 0, matched_records = 0, matched_unique_seeds = 0;
    std::uint64_t search_attempts = 0, match_events = 0, repeat_match_events = 0, fusion_events = 0;
    std::uint64_t converged_records = 0;
};

// 单线程调用；后端修正与建图/渲染须由调用方串行化。
// initialize 返回的共享对象须作为系统参考帧；不接受 Mock 常数深度代替初始化。
class SemiDenseMapper final : public Mapper {
public:
    explicit SemiDenseMapper(const CameraIntrinsics& rectified_camera,
                             const SemiDenseMapperOptions& options = {});
    // integration 的构造契约：七项 MappingParams 统一映射，保留高级 Options 入口。
    SemiDenseMapper(const CameraIntrinsics& rectified_camera, const MappingParams& params);
    // 覆盖公共首帧钩子，避免经 Mapper* 调用时落入默认常数收敛深度实现。
    // SE3 首帧明确建立 scale=1 的局部尺度规范；回环后的帧仍需显式 Sim3。
    KeyframePtr initialize(const Frame& frame, const SE3& camera_to_world) override;
    // 首帧只有 valid=2 的宽先验，没有可供直接法启动的已知深度。
    KeyframePtr initialize(const Frame& frame, const Sim3& camera_to_world);
    // 显式 Sim3 入口，供已知位姿验证或未来 A/C 尺度接口使用；返回新关键帧或空。
    KeyframePtr integrate(const Frame& frame, const Sim3& camera_to_world);
    const KeyframePtr& reference() const { return reference_; }
    const MappingStats& stats() const { return stats_; }
    // 保留全部候选，包括失效、离开视野和已经结束的关键帧记录，防止分母缩水。
    const std::vector<SeedRecord>& seedRecords() const { return records_; }
    SeedStatistics seedStatistics() const;

    // 原接口仅接受 scale=1；发生尺度修正后使用 Sim3 入口（SlamSystem 会自动走该入口）。
    // update 后 process 同一时间戳不会重复融合。reference 必须是上述共享对象。
    void update(const Frame& frame, const SE3& pose) override;
    KeyframePtr process(const Frame& frame, const SE3& pose,
                        const Keyframe& reference) override;
    void update(const Frame& frame, const Sim3& pose) override;
    KeyframePtr process(const Frame& frame, const Sim3& pose,
                        const Keyframe& reference) override;

private:
    struct Seed {
        int x, y;
        DepthFilter filter;
        std::size_t record_index = 0;
        int failed_observations = 0;
    };
    void registerSeed(Seed& seed, std::uint64_t parent_record_id);
    void validateFrame(const Frame& frame, const Sim3& pose) const;
    void addSeeds();
    void publish();
    void updateDepth(const Frame& frame, const Sim3& pose);
    KeyframePtr maybeCreate(const Frame& frame, const Sim3& pose);
    CameraIntrinsics camera_;
    SemiDenseMapperOptions options_;
    KeyframePtr reference_;
    std::vector<Seed> seeds_;
    std::vector<SeedRecord> records_;
    std::uint64_t keyframe_index_ = 0;
    MappingStats stats_;
    std::uint64_t sequence_ = 0, reference_sequence_ = 0;
    double last_timestamp_ = 0.0, processed_timestamp_ = 0.0;
    Sim3 last_pose_, last_observation_relative_;
    bool have_observation_pose_ = false;
};

}  // namespace sdslam
