# mapping 独立几何与极线匹配

当前实现 `triangulate()`、`searchEpipolar()`、`estimateDepthObservation()` 和
单像素 `DepthFilter`，尚未接入 `MockMapper` 或 `SlamSystem`，不负责单目冷启动。
已知位姿只用于独立算法验证。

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
core 的 `MappingParams` 或 YAML 加载逻辑；未来 Mapper 可显式把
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
读取 `filter.state()` 得到值快照，未来 Mapper 再将 rho/sigma/valid 发布到深度图。
滤波器没有共享关键帧所有权、线程同步或自动回环重置；这些仍需集成阶段确定。
不同帧编号也不等于噪声统计独立，调用方需避免把重复图像或强相关观测多次融合。

参数分别集中在 `DepthObservationOptions` 和 `DepthFilterOptions`。尚未改动公共
配置加载；未来 Mapper 应显式传递 `MappingParams::sigma_pixel`、rho 范围和
`convergence_sigma`。局部尺度改变时，均值、标准差及所有 rho 阈值必须同步考虑。

## 验证

在已初始化 MSVC 环境并设置 OpenCV DLL 路径的 Windows 终端执行：

```text
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
ctest --test-dir build -R mapping_epipolar -V
ctest --test-dir build -R mapping_depth_filter -V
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

这些是合成数据的独立算法检查，不等同于真实 TUM 或手机 SLAM 验收结果。
