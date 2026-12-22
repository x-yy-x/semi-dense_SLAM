# mapping 与 viz

当前包含三角化、极线搜索、概率逆深度滤波、深度传播、关键帧管理、真实
`SemiDenseMapper`、独立 `map_from_poses` 工具和 `sdslam_viz`。保留 MockMapper，
尚未替换 SlamSystem 的 Mock 路径。已知位姿工具用于建图评测，不估计相机位姿，
不能替代 A/C 的单目冷启动和主系统联调。运行步骤见 [工具说明](TOOLS.md)，
跨成员问题见 [集成交接](INTEGRATION.md)。

第二阶段以 integration 的 `749e8bf` 为基线，新增 SE3 首帧虚函数覆盖及
`CameraIntrinsics + MappingParams` 构造入口。实际系统调用链、配置回归、
本轮验证结果与交付范围见 [第二阶段记录](STAGE2.md)。

## 输入契约

- 图像必须是已去畸变的 `CV_8UC1` 灰度图。
- `CameraIntrinsics` 的 fx/fy/cx/cy 必须对应这些图像的有效 K 和处理尺寸，
  畸变字段为零。不能直接传入含畸变的原始标定模型。
- `reference_to_current` 的方向为 `p_c = s R p_r + t`，可用
  `relativeSim3(sim3FromSE3(ref.T_wc, ref.scale), sim3FromSE3(cur.T_wc, cur.scale))`
  构造；当前帧没有 scale 字段时，不能擅自假定回环后的尺度仍为 1。
- `rho_min/rho_max` 是参考相机局部的 `1/Z` 区间，Z 为光轴深度。
- 函数不修改输入。应先检查结果的 `status`，匹配成功不代表深度已经收敛。

## 搜索与数值保护

投影用齐次形式 `h(rho) = K_c (s R q_r + t rho)`。先在 rho 区间上施加正深度
和 patch 视口的线性约束，再投影端点，避免直接连接跨越相机平面的两点。
可见极线段按不超过 `sample_step_pixels` 的均匀像素间距采样。

patch 用双线性插值，去均值并归一化后计算 ZNCC。参考或目标低纹理拒绝；
最佳分数不足、非邻近候选分数过近、最佳点位于搜索端点均不输出深度。
内部峰通过三点抛物线细化，只有重新采样的分数不下降才采用细化位置。
匹配后检查沿极线梯度，并调用三角化的正深度、视差和双向重投影检查。

`kSearchLimitExceeded` 表示区间超出计算预算，不会静默截掉部分区间或增大
采样步长。`kInsufficientSearchLength` 表示极线段不足两个采样间隔，不能
稳定拟合峰值。二者均应由后续 Mapper 延后观测或调整先验，不应当作外点。

## 参数与当前限制

参数集中在 `EpipolarSearchOptions`，每项在头文件标注单位。当前没有修改
core 的 `MappingParams` 或 YAML 加载逻辑；真实 Mapper 已显式把
`MappingParams::zncc_window` 赋给同名搜索选项，rho 范围直接作为函数参数传入。
新增门限尚未接入 `config/mapping.yaml`，不得声称修改 YAML 就会影响本函数。

当前 patch 仅做平移对齐，未实现仿射/透视 patch 变形、多尺度搜索或双向匹配；
适合相邻帧局部形变较小的情况。遮挡或沿极线的偶然相似纹理仍可能通过匹配。
图像插值带来的相关噪声和位姿不确定度尚未建模。逆深度观测标准差由下述独立
组件估计。ZNCC 仅对未饱和的正增益仿射亮度变化较稳定。

## 逆深度观测不确定度

`estimateDepthObservation()` 假设参考像素和位姿固定，当前匹配点只有沿极线
方向的像素标准差 `sigma_pixel`。令 `a=s*R*q_r`、`b=t`，有：

```text
u(rho) = fx * (a_x + b_x*rho) / (a_z + b_z*rho) + cx
du/drho = fx * (b_x - ((a_x+b_x*rho)/(a_z+b_z*rho))*b_z) / (a_z+b_z*rho)
J = [du/drho, dv/drho]
sigma_rho = sigma_pixel / ||J||
```

横向平移且 scale=1 时退化为 `sigma_rho=sigma_pixel/(fx*baseline)`；一般运动
不能直接用平移模长代替该横向基线。函数还对目标像素沿极线作 ±sigma_pixel
扰动并重新三角化：出界、负深度、视差不足或偏离一阶预测过大都会拒绝观测。
输出是参考局部逆深度的**标准差**，不是方差，不包含参考定位与位姿协方差。

## Gaussian–Uniform 概率滤波

每个候选像素持有一个 `DepthFilter`，内部保存高斯均值/方差和 Beta 参数
`alpha/beta`。不向公共 `DepthMap` 增加字段。设观测为 z、观测方差为 tau²，
先验为 `N(rho;mu,v)*Beta(pi;a,b)`，混合观测模型为：

```text
p(z|rho,pi) = pi*N(z;rho,tau²) + (1-pi)*Uniform(z;rho_min,rho_max)
D = rho_max-rho_min
C1 = a/(a+b) * N(z;mu,v+tau²)
C2 = b/(a+b) / D
w = C1/(C1+C2)
K = v/(v+tau²)
mu_g = mu + K*(z-mu)
v_g = v*tau²/(v+tau²)
mu_new = w*mu_g + (1-w)*mu
v_new = w*v_g + (1-w)*v + w*(1-w)*(mu_g-mu)²
```

Beta 后验是 `w*Beta(a+1,b)+(1-w)*Beta(a,b+1)`，按均值和方差矩匹配为新的
Beta 分布。实现使用对数似然计算 w、稳定混合方差公式，并设方差下限及 Beta
浓度上限。这里是混合似然下的近似后验更新，不是简单的两高斯加权平均。
高斯先验没有额外做区间截断归一化；rho 区间定义均匀外点模型及接口有效范围。

- `initialize(rho,sigma)` 建立先验并置 `valid=2`，即使初始 sigma 很小也不宣称收敛。
- 至少有指定数量的内点观测、内点概率达标且 sigma 达标才置 `valid=1`。
- 持续矛盾观测可使内点概率降低并将种子置 `valid=0`；恢复必须显式重新初始化。
- 已收敛种子继续接收观测，其状态可以降回未收敛或无效。
- 观测编号在每个种子内必须严格递增，重复/乱序观测被拒绝，避免同一帧重复融合。
- 无效/区间外观测、未成功匹配、纯旋转或不可见不等于已确认外点，不应更新概率。
- 只有有效且区间内的观测进入混合模型，由后验权重判定高斯/外点分支。
- 非法输入、重复编号及数值失败均不改变滤波状态；返回的 sigma 是内部方差的平方根。

典型调用顺序是：匹配成功 -> 估计观测成功 -> `filter.update(observation, frame_id)`。
读取 `filter.state()` 得到值快照，真实 Mapper 将 rho/sigma/valid 发布到深度图。
滤波器没有共享关键帧所有权、线程同步或自动回环重置；这些仍需集成阶段确定。
不同帧编号也不等于噪声统计独立，调用方需避免把重复图像或强相关观测多次融合。

参数分别集中在 `DepthObservationOptions` 和 `DepthFilterOptions`。尚未改动公共
配置加载；`mapperOptionsFromParams` 显式传递 `MappingParams::sigma_pixel`、rho 范围和
`convergence_sigma`。局部尺度改变时，均值、标准差及所有 rho 阈值必须同步考虑。

## 深度传播

`projectDepth()` 把一个参考像素的逆深度分布转到目标相机。相对位姿为
`S_target_reference = S_world_target.inverse() * S_world_reference`，每个绝对
Sim(3) 由关键帧当前的 `T_wc/scale` 构造，不能使用回环前缓存的位姿。令
`A=(s*R*q_reference)_z`，有：

```text
rho_target = rho_reference / (A + t_z*rho_reference)
J = A / (A + t_z*rho_reference)^2
sigma_target = hypot(abs(J)*sigma_reference, process_sigma)
```

内部和公开字段均明确 sigma 是标准差。`process_sigma` 是目标逆深度域的额外
标准差，默认 0，不冒充由前端提供的位姿协方差。先验证三倍标准差区间没有
穿过 rho=0 或目标相机平面，并检查一阶近似误差，之后才能输出传播结果。
相对尺度为 s 且无平移时，rho 和 sigma 均除以 s。这里是在改变深度的宿主
相机坐标；后端仅修改原关键帧的世界 Sim(3) 时，不应额外重复缩放其局部深度。

`propagateDepth()` 对整张深度图作最近像素投影，独立分配目标矩阵：

- valid=0 不传播；valid=2 不因传播自动变为 1。
- 已收敛点只有目标 sigma 仍达标才保留 valid=1，否则降为 2。
- 多个源像素投到同一格子时，先以最大 rho 确定近表面；远表面被遮挡。
- 同一表面同时要求统计一致和较小的相对 rho 差，然后保留 sigma 最小的候选。
- 相邻源像素可能相关，不做多次高斯融合、不因碰撞增加置信度。
- 输出 `source_pixels` 记录选中源像素 (u,v)，可供后续迁移私有滤波状态。
- 空洞保持 rho/sigma/valid=0，来源 (-1,-1)，不会填充虚构深度。

批量传播采用排序分组处理碰撞，时间复杂度 O(N log N)，N 为投影成功的候选数；
这是当前可验证的实现，尚未针对大图做性能优化。最近像素离散化会产生横向位置
误差，不保证栅格反投影与原始世界点完全一致；连续坐标可用 `projectDepth()`。
深度边缘、旋转导致的重采样、像素位置不确定度仍需要新关键帧中的真实观测验证。

## 关键帧判定与创建

`decideKeyframe()` 每次读取参考关键帧的当前位姿、尺度和深度，不缓存后端可能
修正的数据。达到最小帧间隔、具备足够可信收敛深度后，满足任一条件建议创建：

```text
translation_ratio = ||t_current-t_reference|| / (reference.scale * median(Z_reference))
translation_ratio > threshold
relative_rotation_degrees > threshold
tracked_visible_fraction < threshold  // 仅在调用方明确提供时启用
```

深度中值只统计 valid=1、有限正 rho/sigma 且相对标准差达标的像素。默认平移
比例 0.1、旋转 8 度，与已有 MappingParams 一致。最小帧间隔默认 3，最少可信
深度 30。当前 Frame 不含 scale，因此使用显式 Sim(3) 参数，不默认继承未知尺度。

文档要求跟踪有效像素比例，但公共 Mapper 不接收该信息，TrackStats 也没有其
分母。接口用可选的 `tracked_visible_fraction` 表达；不能擅自把 inlier_ratio
当成同一指标。调用方应只对跟踪成功帧做判定，LOST 恢复仍由系统负责。

`createPropagatedKeyframe()` 在已知当前位姿和旧参考深度的前提下返回新对象：
保存时间戳、T_wc、scale，深拷贝灰度 level 0，生成默认 4 层 pyrDown 金字塔，
传播深度并要求至少 30 个收敛点。失败返回空指针，旧参考不变。id 保留 -1，
ORB 留空，交由 Map/后端处理；不自动切换 Map、不修改输入、不生成常数深度。
此低层函数不能解决首帧初始化，也不迁移 Beta 参数和观测编号；真实 Mapper
利用来源映射复制原滤波器，再通过 `reanchor()` 迁移均值和标准差，保留历史。

金字塔使用 OpenCV pyrDown 的坐标约定；后续前端每层 K 需与该采样方式一致。
目前只保存 level 0 深度，未生成多层深度或梯度图；新区域候选、参考帧生命周期和
滤波状态迁移由真实 Mapper 管理。回环与当前帧尺度同步仍需 A/C 集成。

## 真实建图器的生命周期

构造时传入有效 K 和 `SemiDenseMapperOptions`。`initialize(frame, Sim3)` 返回
共享首关键帧：按网格梯度选点，每个候选建立宽高斯/Beta 先验，只有 valid=2。
先验均值是配置区间中点、标准差为区间宽度除以 sqrt(12)，不是真实测量深度。
主系统需要先解决相机运动初始化，才能不断提供足够视差的可靠位姿。

每帧 `integrate(frame, Sim3)` 依次进行运动检查、极线匹配、观测不确定度计算、
概率融合、深度发布和关键帧判定。未收敛像素搜索完整 rho 区间；已收敛像素搜索
mu±max(3*sigma,0.05)，保留用于唯一性检查的宽度。无匹配/低纹理/几何退化仅跳过，
不当作已确认外点扣除概率。接近重复观察位置的帧跳过，时间戳必须严格递增；
同一时间戳允许 update/process 重入但不重复融合，不允许同一时间戳改位姿。

新关键帧沿用可靠深度和滤波历史，补充空洞候选；传播到配置 rho 范围外的像素
丢弃。rho 范围固定在宿主相机局部单位，调用方必须选择适合场景/尺度的范围。
任何初始先验、传播或计数复制都不会自动把 valid=2 变为 valid=1。

覆盖 integration 已冻结的 `Mapper::initialize(Frame, SE3)`，委托给现有 Sim3
初始化实现，避免使用基类的常数收敛深度。最新 SlamSystem 已调用这个首帧钩子，
独立调用者仍须先初始化并持有同一参考指针。SE3 入口只允许参考 scale=1；回环出现非单位尺度后明确
报错，必须由集成方改用显式 Sim3 入口。此版本不能只在 main 中替换构造函数。

实例、共享关键帧字段和 cv::Mat 均要求调用方串行访问；没有后台线程。种子最多
2000，默认网格间距 3、梯度门限 10，全部在 Options 中可配置。没有动态场景模型、
完整位姿协方差、长期失效种子重试或自动重定位，不能宣称达到实时鲁棒 SLAM。

## 点云与可视化

`extractPointCloud()` 只使用 valid=1、有限正 rho/sigma 且相对标准差达标的像素，
反投影后调用 `Keyframe::transformToWorld()`。库默认取参考灰度，也可传入
`CloudColorOptions{kDepth,min,max}` 按固定区间的 TURBO 深度色着色。颜色依据
宿主关键帧的 `scale/rho`（世界长度单位），不是世界 Z 或观察相机 Z；显示与 PLY
共用同一份 RGB，OpenCV 渲染时转为 BGR。CLI 默认深度色，支持 `--cloud-color=gray`。
后端改变位姿/尺度
后重新提取；局部 rho 不重复缩放。PLY 是各关键帧观测的集合，不是去重地标地图。

`colorizeDepth()` 用固定深度范围着色，0 黑色、2 灰色、1 深度色；
`renderPointCloud()` 用观察相机和 z-buffer 剔除后方/遮挡点；`renderTrajectory()`
绘制世界 X-Z 关键帧轨迹。GUI 事件循环位于独立工具，viz 库本身不创建窗口。
非有限值、错误布局、非法相机或位姿均有显式处理。

## 验证

在已初始化 MSVC 环境并设置 OpenCV DLL 路径的 Windows 终端执行：

```text
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
ctest --test-dir build -R mapping_epipolar -V
ctest --test-dir build -R mapping_depth_filter -V
ctest --test-dir build -R mapping_keyframes -V
```

`test_mapping` 保留已知对应的几何测试；`test_epipolar` 用固定种子的纹理平面
和独立单应性渲染生成双视图，不把真值匹配点传给搜索函数。每个数值场景固定
100 个候选，要求至少 80 个同时满足深度相对误差 <5% 和像素误差 <0.5 px，
失败点也计入分母。场景包括水平、垂直、斜向运动，亮度变化以及非单位尺度
和不同有效 K。另外覆盖纯旋转、低纹理、重复纹理、非连续 ROI、边界峰、
跨相机平面和图像边界的区间裁剪、非法输入及搜索预算。

`test_depth_filter` 验证横向基线解析标准差、非单位尺度、一般运动的蒙特卡洛
标准差、联合概率密度数值积分与后验矩一致性、20% 外点序列、重复观测防护、
种子失效/重置及长序列数值稳定性，并串联合成图像匹配、观测估计和深度滤波。

`test_keyframe_mapping` 检查连续 Sim(3) 传播的世界坐标一致性、标准差的数值
雅可比、有效状态、近远表面碰撞、空洞和非法数据、尺度一致的关键帧判定，以及
关键帧创建后的图像/深度所有权和金字塔结构。

`test_semi_dense_mapper` 检查从宽先验到多关键帧收敛的完整链路、重复帧防护、
滤波状态迁移和显式尺度接口；新增“正确收敛且深度误差 <5% / 全部候选记录 ≥80%”
断言，同时保留原收敛点精度 ≥95% 等要求。`test_pose_sequence` 检查时间关联与位姿插值。
`test_viz` 检查最新 Sim3 点云、深度状态、遮挡和文件输出；显式启用的
`mapping_cli` 自行生成合成序列，验证工具、独立传感器评测和错误退出码。
`mapping_config` 检查七项非默认 YAML 参数、非法值和整个数值过程一致性；
启用 `SDSLAM_MAPPING_CLI_TESTS` 后另有 `mapping_system`，直接使用真实 SlamSystem
验证共享参考、去重、关键帧迁移、LOST 不积分及模拟后端尺度写回。

详细环境、TUM 实测指标、修改文件及验收边界见 [验证记录](VALIDATION.md)。
合成算法检查和已知位姿的 TUM 建图评测都不等同于自主单目 SLAM 或手机验收。

## 候选与匹配统计

`seedRecords()` 保留整个实例生命周期内的候选记录：每个关键帧中的一次入选分配
`record_id`；首次选择的新种子分配 `seed_id`，传播保留该 seed_id，并记录父 record_id。
同一个 seed_id 是算法上的继承关系，不保证不同 seed_id 属于不同物理空间点。
`candidate_records = unique_seeds + propagated_records`，未收敛、失效、移出视野的旧
记录也保留；预算之外未被选中的图像像素不是本实验候选，不宣称全图高梯度覆盖率。

逐记录统计搜索次数、成功匹配次数和实际滤波更新次数；传播记录的计数从零开始，
不复制父记录的计数，滤波器内部 Beta/观测历史仍正常继承。匹配成功可能在观测
不确定度校验时被拒绝，所以成功匹配数与融合数分别报告。成功匹配唯一种子数按
seed_id 去重；重复匹配次数 = 总成功匹配次数 − 成功匹配唯一种子数。
另提供至少一次匹配的记录数，避免混淆“每关键帧候选记录”和“继承链种子”。

旧关键帧记录冻结在结束更新时的状态，当前关键帧记录随发布更新。该审计记录会随
关键帧数增长；没有长期日志裁剪机制。调用方必须串行读取，后端若直接改写局部深度，
须先解决与滤波器/审计状态的一致性，不可把审计快照当作后端修正后的实时深度。
