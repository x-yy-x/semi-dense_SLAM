# B 模块集成交接（第二阶段）

基线：integration `749e8bf`，C 的交接日期 2026-12-19。B 本地第一阶段成果
`3624b82` 尚未推送，本轮在独立 worktree 中迁入并适配；不修改原 feat/mapping
工作区，不改 core/app/camera/frontend/backend 或公共构建文件。实际验证见
[STAGE2.md](STAGE2.md)，第一阶段历史结果见 [VALIDATION.md](VALIDATION.md)。

## 已适配的冻结接口

```cpp
auto mapper = std::make_unique<sdslam::SemiDenseMapper>(
    rectified_intrinsics, sdslam::loadMappingParams(mapping_path));
// 交给 SlamSystem。它通过 Mapper* 调用 initialize(Frame, SE3)，不需要手工重复初始化。
```

`include/sdslam/mapping/semi_dense_mapper.h:59` 覆盖 C 新增的 SE3 首帧钩子，
委托现有 Sim3 初始化函数，复用先验、候选和私有滤波状态。返回同一个共享关键帧，
由 Map 分配 ID；未知深度只有 valid=2。默认 Mock 初始化与 MockMapper 均保留。
单独的 Sim3 initialize/integrate 接口继续支持显式尺度输入。

`src/app/slam_system.cpp:38` 初始化，`:46`/`:47` 保存同一个共享对象；成功跟踪后
`:99` update、`:100` process，失败跟踪在 `:85` 提前返回。真实 Mapper 以时间戳
去重、以单调序号更新滤波，每帧最多融合一次，process 负责关键帧切换。新参考传播
rho/sigma，继承 Beta/观测历史，补充新候选，不复制审计记录的局部匹配计数。
系统首帧位姿规范为单位 SE3、scale=1；不是由单目图像恢复的绝对尺度。

## 参数与有效内参

`src/core/config.cpp` 的 loadMappingParams 已加载七项参数，无须修改 C 的加载代码。
`src/mapping/semi_dense_mapper.cpp:12` 统一映射：

| 参数 | 使用位置 |
|---|---|
| zncc_window | search.zncc_window |
| rho_min / rho_max | filter 的初始化区间和每帧极线搜索区间 |
| sigma_pixel | observation.sigma_pixel |
| convergence_sigma | filter 与 creation.propagation.convergence_sigma |
| keyframe_translation_ratio | policy.translation_ratio |
| keyframe_rotation_deg | policy.rotation_degrees |

构造函数委托上述映射，没有重写算法。mapping_config 从临时 YAML 加载全部
非默认值，对照手工 Options 的完整数值输出；七项非法值均要求被算法校验拒绝。
额外种子预算等参数仍由 Options 控制，未擅自扩展公共 YAML。

输入必须是已去畸变 CV_8UC1；K 必须对应处理尺寸与 Camera::rectifiedK()，畸变
字段为零。不能把原始含畸变的 K 注入真实 Mapper，也不能用新 K 解读旧关键帧。

## 仍需 A/C 提供的契约

| 问题 | 实际代码依据 | 责任与建议 |
|---|---|---|
| 真实 DirectTracker 未实现 | src/frontend/tracker.cpp:5 只有 MockTracker，CMake 仅 tracker/preprocessor | A 实现运动估计、失败判断与重定位；本轮已知运动 Tracker 仅在测试内 |
| 单目冷启动 | 首帧 valid=2，MockTracker 只返回静止先验 | A/C 协商两视图启动、尺度规范和可靠初始深度；不要把未收敛先验当真值 |
| 当前帧尺度反馈缺失 | Frame/Tracker/Mapper 公共入口只含 SE3；slam_system.cpp:113 仅回写 SE3 | C/A 定义跟踪局部单位及当前尺度传递，之后接入 B 显式 Sim3；本轮拒绝非单位参考尺度的 SE3 更新 |
| 覆盖率接口缺失 | core/types.h 的 TrackStats 没有有效投影分母，Mapper 不接 TrackStats | A 定义候选数/有效投影数，C 提供传递通道；不能用 inlier_ratio 假冒覆盖率 |
| 主程序未接真实建图及参数 | app/main.cpp:144 仍构造 MockMapper，未读取 mapping 配置 | C 添加 mapping_config 参数并构造真实 Mapper；B 不提交 main 接线 |
| 去畸变链路不一致 | app/main.cpp:139 只处理首帧，后续循环直接 processFrame；video_source.cpp:99 仅读图缩放 | A/C 统一每一帧的去畸变和有效 K，backend 也使用有效 K |
| 后端消费未收敛深度 | backend/orb_loop_detector.cpp:27、orb_backend.cpp:31 只排除 valid=0 | C 改为 valid=1，并检查有限正 rho/sigma 与置信度；否则宽先验可污染 Sim3/BA |
| 字段并发一致性 | core/map.cpp 返回共享指针，容器锁不保护 pointed-to 字段 | C 在建图、后端修正和可视化之间串行化或提供快照 |
| A/B 金字塔光度一致性 | frontend/preprocessor.cpp 先 GaussianBlur；B 首层保留原灰度 | A 明确直接法参考/当前图的相同预处理；不能只平滑一侧或重复平滑 |

覆盖率底层 decideKeyframe 已支持 optional 比例；当前真实 Mapper 传 nullopt，
仅按平移/旋转触发，不伪造数据。接口补齐后再接入，当前不修改冻结签名。

## Sim3 和后端边界

相对变换为 S_current_world.inverse() * S_reference_world；rho=1/Z，sigma 是
标准差。更换宿主相机时按雅可比传播；后端只改关键帧世界位姿/尺度时，不重复缩放
局部 rho/sigma。点云每次调用 transformToWorld，深度色用宿主 scale/rho，PLY 是快照。

新增系统测试让测试后端在真实 SlamSystem 的 detectLoop→optimize 路径中写回全局
Sim3，验证点云按该变换变化、重复提取不重复缩放、rho/sigma 不变。下一帧系统仍
只有 SE3，因此测试明确要求抛出 logic_error 且无新增融合。这是缺口保护测试，
不是“闭环后持续跟踪已通过”。C 当前没有捕获这个异常；正式启用回环前必须解决。
真实 OrbBackend 的合成回环链路仍由 C 的 test_app/test_backend 覆盖。

## 文档冲突及验收边界

- 12 月 19 日交接称真实 Mapper/viz 尚未实现：对远程 integration 当时成立；
  本地 3624b82 已完成独立实现但未推送，本轮迁入并适配，不重复重写。
- 交接 4.2 的 MockTracker 验收仅能得到首关键帧和未收敛深度图；零基线不能生成
  可信收敛点云。几何精度须用独立已知运动测试；不能宣称 Mock 完成了单目 SLAM。
- core/types.h:12 首句仍误写世界到相机；公式及实际约定为相机到世界。
- 技术方案的滤波公式只列高斯分支；B 的 Gaussian–Uniform/Beta 混合后验仍保留。
- mapping.yaml 的 1/m 注释仅在当前尺度单位为米时成立，单目阶段没有天然米制尺度。
- 没有实测真实 DirectTracker、手机/室外、20 FPS 整机、真实回环地图或估计轨迹 ATE。
  这些不能由已知位姿 TUM 或合成系统测试替代。
