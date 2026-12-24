#include <cmath>
#include <iostream>
#include <stdexcept>
#include "mapping_synthetic_scene.h"
#include "sdslam/mapping/semi_dense_mapper.h"

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main() {
    using namespace sdslam;
    MappingSyntheticScene scene;
    auto options = mapperOptionsFromParams(MappingParams{});
    options.max_seeds = 240;
    options.filter.rho_min = 0.1; options.filter.rho_max = 0.5;
    SemiDenseMapper mapper(scene.camera, options);
    Frame frame; frame.gray = scene.render(0); frame.timestamp = 1;
    Sim3 pose;
    auto first = mapper.initialize(frame, pose);
    CHECK(first->id == -1 && first->pyramid.size() == 4);
    CHECK(cv::countNonZero(first->depth.valid == 1) == 0);
    CHECK(cv::countNonZero(first->depth.valid == 2) == 240);
    frame.gray.setTo(0);
    CHECK(cv::countNonZero(first->pyramid.front()) > 0);
    frame.gray = scene.render(0); frame.timestamp = 2;
    mapper.integrate(frame, pose);
    CHECK(mapper.stats().insufficient_motion && mapper.stats().fused == 0);
    CHECK(cv::countNonZero(first->depth.valid == 1) == 0);
    std::vector<KeyframePtr> keyframes{first};
    CHECK(mapper.seedStatistics().candidate_records == 240);
    CHECK(mapper.seedStatistics().match_events == 0);
    std::size_t total_fused = 0;
    for (int i = 1; i <= 45; ++i) {
        pose.translation.x() = 0.04 * i;
        frame.gray = scene.render(pose.translation.x()); frame.timestamp = 2 + i;
        auto previous = mapper.reference();
        mapper.update(frame, se3FromSim3(pose));
        total_fused += mapper.stats().fused;
        const cv::Mat before = previous->depth.sigma.clone();
        auto created = mapper.process(frame, se3FromSim3(pose), *previous);
        CHECK(cv::norm(before, previous->depth.sigma, cv::NORM_INF) == 0);
        if (created) keyframes.push_back(created);
        const cv::Mat repeated = mapper.reference()->depth.sigma.clone();
        const auto events_before = mapper.seedStatistics();
        CHECK(!mapper.integrate(frame, pose));
        CHECK(mapper.seedStatistics().match_events == events_before.match_events);
        CHECK(mapper.seedStatistics().candidate_records == events_before.candidate_records);
        CHECK(cv::norm(repeated, mapper.reference()->depth.sigma, cv::NORM_INF) == 0);
    }
    std::size_t converged = 0, accurate = 0;
    for (auto& kf : keyframes) {
        for (int y = 0; y < scene.camera.height; ++y) for (int x = 0; x < scene.camera.width; ++x) {
            if (kf->depth.valid.at<unsigned char>(y, x) != 1) continue;
            ++converged;
            if (std::abs(1.0 / kf->depth.rho.at<float>(y, x) - scene.depth) / scene.depth < 0.05) ++accurate;
        }
    }
    std::cout << "mapper: keyframes=" << keyframes.size() << ", fused=" << total_fused
              << ", converged=" << converged << ", within 5%=" << accurate << "\n";
    CHECK(keyframes.size() >= 2 && keyframes.size() <= 8);
    CHECK(converged >= 150 && accurate >= converged * 0.95);
    // 分母包含每次入选的全部候选记录，含未收敛/失效/传播记录；不按成功匹配筛选。
    const auto audit = mapper.seedStatistics();
    CHECK(audit.candidate_records == keyframes.size() * options.max_seeds);
    CHECK(audit.candidate_records == audit.unique_seeds + audit.propagated_records);
    CHECK(audit.propagated_records > 0 && audit.matched_unique_seeds <= audit.unique_seeds);
    CHECK(audit.match_events == audit.matched_unique_seeds + audit.repeat_match_events);
    CHECK(audit.fusion_events == total_fused && audit.converged_records == converged);
    std::size_t correct_records = 0;
    for (const auto& record : mapper.seedRecords()) {
        CHECK(record.fused_observations <= record.successful_matches);
        CHECK(record.successful_matches <= record.search_attempts);
        CHECK(record.keyframe_index < keyframes.size());
        if (record.parent_record_id) {
            CHECK(record.parent_record_id < record.record_id);
            const auto& parent = mapper.seedRecords().at(record.parent_record_id - 1);
            CHECK(record.seed_id == parent.seed_id && record.keyframe_index == parent.keyframe_index + 1);
        } else CHECK(record.seed_id == record.record_id);
        if (record.valid == 1 && std::abs(1.0 / record.rho - scene.depth) / scene.depth < 0.05)
            ++correct_records;
    }
    CHECK(correct_records == accurate);
    CHECK(correct_records >= 0.80 * audit.candidate_records);
    std::cout << "all-candidate audit: records=" << audit.candidate_records
        << ", unique_seeds=" << audit.unique_seeds << ", propagated=" << audit.propagated_records
        << ", matched_records=" << audit.matched_records << ", matched_unique=" << audit.matched_unique_seeds
        << ", matches=" << audit.match_events << ", repeat_matches=" << audit.repeat_match_events
        << ", converged=" << audit.converged_records << ", correct=" << correct_records
        << ", correct/all=" << double(correct_records) / audit.candidate_records << '\n';
    bool threw = false;
    frame.timestamp = 1;
    try { mapper.integrate(frame, pose); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    mapper.reference()->scale = 2.0;
    threw = false;
    try { mapper.update(frame, se3FromSim3(pose)); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
    // 全局 Sim3 修正同时作用于当前位姿和参考帧，局部深度不应被直接缩放。
    auto ref = mapper.reference();
    ref->T_wc.translation() *= 2.0;
    pose.translation *= 2.0; pose.scale = 2.0;
    frame.timestamp = 100;
    mapper.integrate(frame, pose);
    CHECK(mapper.reference()->scale == 2.0);

    // 已有基线后在同一相机中心原地转动，不能通过旋转 t 向量伪造新平移。
    SemiDenseMapper stationary(scene.camera, options);
    Frame probe; probe.timestamp = 1; probe.gray = scene.render(0);
    stationary.initialize(probe, Sim3{});
    Sim3 moved; moved.translation.x() = 0.2;
    probe.timestamp = 2; probe.gray = scene.render(0.2);
    stationary.integrate(probe, moved);
    CHECK(stationary.stats().fused > 0);
    const cv::Mat stationary_sigma = stationary.reference()->depth.sigma.clone();
    moved.rotation = Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitY()).toRotationMatrix();
    probe.timestamp = 3;
    stationary.integrate(probe, moved);
    CHECK(stationary.stats().insufficient_motion && stationary.stats().fused == 0);
    CHECK(cv::norm(stationary_sigma, stationary.reference()->depth.sigma, cv::NORM_INF) == 0);

    SemiDenseMapper flat(scene.camera, options);
    frame.timestamp = 1; frame.gray.setTo(100);
    flat.initialize(frame, Sim3{});
    CHECK(flat.stats().seeds == 0);
    frame.timestamp = 2;
    flat.integrate(frame, pose);
    CHECK(flat.stats().converged == 0);

    // 换参考只变换均值/标准差，不能伪造额外观测或重置 Beta。
    DepthFilter filter;
    CHECK(filter.initialize(0.25, 0.1));
    for (std::uint64_t i = 1; i <= 30; ++i) {
        DepthObservation observation; observation.status = DepthObservationStatus::kSuccess;
        observation.rho = 0.25; observation.sigma = 0.01;
        filter.update(observation, i);
    }
    const auto before = filter.state();
    CHECK(before.valid == 1);
    CHECK(filter.reanchor(0.125, before.sigma * 0.5));
    const auto after = filter.state();
    CHECK(after.observations == before.observations && after.alpha == before.alpha && after.beta == before.beta);
    CHECK(after.valid == 1 && after.sigma == before.sigma * 0.5);
    CHECK(!filter.reanchor(-1, 0.01));
    DepthObservation obs; obs.status = DepthObservationStatus::kSuccess; obs.rho = 0.125; obs.sigma = 0.01;
    CHECK(filter.update(obs, 30).status == DepthFilterUpdateStatus::kDuplicateOrOutOfOrder);
    // 每个有纹理的 32x32 区域均应得到种子；反查只能融合通过双向检查的观测。
    auto checked_options = options;
    checked_options.balance_tiles = checked_options.reverse_check = true;
    SemiDenseMapper checked(scene.camera,checked_options);
    Frame input; input.gray = scene.render(0);
    auto host = checked.initialize(input,Sim3{});
    for (int y=0; y<160; y+=32) for (int x=0; x<240; x+=32) {
        const cv::Rect tile(x,y,std::min(32,240-x),32);
        CHECK(cv::countNonZero(host->depth.valid(tile)) >= 1);
    }
    for (int i=1; i<=20; ++i) {
        Sim3 next; next.translation.x()=0.04*i;
        input.timestamp=i;
        input.gray=scene.render(next.translation.x());
        checked.update(input,next);
    }
    CHECK(checked.stats().converged >= 150);
    size_t good = 0;
    for (const auto& r : checked.seedRecords())
        if (r.valid==1 && std::abs(1/r.rho-scene.depth)<0.05*scene.depth) ++good;
    CHECK(good >= 0.95*checked.stats().converged);
    std::cout << "test_semi_dense_mapper passed\n";

    // 逐 seed 并行只改变调度：串行与 4 线程应产生完全相同的记录、统计与深度图。
    {
        auto serial_options = options;
        serial_options.worker_threads = 1;
        auto parallel_options = options;
        parallel_options.worker_threads = 4;
        SemiDenseMapper serial(scene.camera, serial_options);
        SemiDenseMapper parallel(scene.camera, parallel_options);
        Frame pframe; Sim3 ppose; pframe.timestamp = 1; pframe.gray = scene.render(0);
        serial.initialize(pframe, ppose); parallel.initialize(pframe, ppose);
        for (int i = 1; i <= 20; ++i) {
            ppose.translation.x() = 0.04 * i;
            pframe.gray = scene.render(ppose.translation.x());
            pframe.timestamp = 2 + i;
            serial.update(pframe, ppose);
            parallel.update(pframe, ppose);
        }
        const auto a = serial.seedStatistics(), b = parallel.seedStatistics();
        CHECK(a.searched_records == b.searched_records && a.match_events == b.match_events &&
              a.fusion_events == b.fusion_events && a.converged_records == b.converged_records);
        CHECK(serial.seedRecords().size() == parallel.seedRecords().size());
        for (std::size_t i = 0; i < serial.seedRecords().size(); ++i) {
            const auto& x = serial.seedRecords()[i]; const auto& y = parallel.seedRecords()[i];
            CHECK(x.record_id == y.record_id && x.seed_id == y.seed_id &&
                  x.parent_record_id == y.parent_record_id && x.keyframe_index == y.keyframe_index &&
                  x.x == y.x && x.y == y.y && x.search_attempts == y.search_attempts &&
                  x.successful_matches == y.successful_matches &&
                  x.fused_observations == y.fused_observations && x.valid == y.valid &&
                  x.rho == y.rho && x.sigma == y.sigma);
        }
        CHECK(cv::norm(serial.reference()->depth.rho, parallel.reference()->depth.rho, cv::NORM_INF) == 0);
        CHECK(cv::norm(serial.reference()->depth.sigma, parallel.reference()->depth.sigma, cv::NORM_INF) == 0);
        CHECK(serial.stats().matched == parallel.stats().matched &&
              serial.stats().fused == parallel.stats().fused);
        CHECK(a.fusion_events > 0);  // 确认并行路径确实做了实际搜索/融合，而不是空跑。
        std::cout << "parallel == serial: matched=" << a.match_events << ", fused=" << a.fusion_events << "\n";
    }
    return 0;
}
