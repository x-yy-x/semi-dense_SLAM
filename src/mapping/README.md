# mapping 独立几何与极线匹配

当前实现 `triangulate()` 与 `searchEpipolar()`，尚未接入 `MockMapper` 或
`SlamSystem`，不负责单目冷启动。已知位姿只用于独立算法验证。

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
图像插值带来的相关噪声、位姿不确定度及逆深度观测标准差尚未建模，将由后续
概率深度滤波阶段处理。ZNCC 仅对未饱和的正增益仿射亮度变化较稳定。

## 验证

在已初始化 MSVC 环境并设置 OpenCV DLL 路径的 Windows 终端执行：

```text
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
ctest --test-dir build -R mapping_epipolar -V
```

`test_mapping` 保留已知对应的几何测试；`test_epipolar` 用固定种子的纹理平面
和独立单应性渲染生成双视图，不把真值匹配点传给搜索函数。每个数值场景固定
100 个候选，要求至少 80 个同时满足深度相对误差 <5% 和像素误差 <0.5 px，
失败点也计入分母。场景包括水平、垂直、斜向运动，亮度变化以及非单位尺度
和不同有效 K。另外覆盖纯旋转、低纹理、重复纹理、非连续 ROI、边界峰、
跨相机平面和图像边界的区间裁剪、非法输入及搜索预算。

这些是合成数据的独立算法检查，不等同于真实 TUM 或手机 SLAM 验收结果。
