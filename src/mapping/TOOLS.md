# B 独立工具使用说明

`map_from_poses` 使用已知相机位姿验证建图，不执行前端跟踪，不输出估计轨迹。
所有结果标记为 known-pose mapping evaluation。若位姿来自 groundtruth.txt，
报告必须写“真值位姿辅助的建图评测”，不能写成单目 SLAM 运行结果。

下面保留第一阶段工具说明。第二阶段 worktree 的 Windows 构建目录为
`out/msvc-stage2`，14 项测试和新产物路径、完整复现命令见 [STAGE2.md](STAGE2.md)。

## 构建与测试

在 Windows x64 MSVC 开发者终端、仓库根目录，OpenCV DLL 已加入 PATH 后：

```bat
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

原 build 缓存的编译器已卸载时，不要用 Linux CMake 重配它。可在 Windows
开发者终端另建目录（OpenCV 路径按本机填写）：

```bat
cmake -S . -B out/mapping-msvc -G Ninja -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="你的OpenCV目录/build" -DOpenCV_ARCH=x64 -DOpenCV_RUNTIME=vc16 -DSDSLAM_MAPPING_CLI_TESTS=ON
cmake --build out/mapping-msvc --parallel 4
ctest --test-dir out/mapping-msvc --output-on-failure
```

Eigen 可按原根构建自动下载；离线时复用已有 Eigen 3.4.0 至新目录 third_party。
SDSLAM_MAPPING_CLI_TESTS 默认 OFF；显式 ON 才将合成 CLI 集成检查加入 CTest。
以下路径以本次独立验证目录为例；使用原 build 时替换前缀即可。

## TUM 运行

准备序列目录（rgb.txt、rgb 图像、位姿文件）和对应标定；输出目录必须是新目录：

```bat
out\mapping-msvc\src\mapping\map_from_poses.exe --images=data/rgbd_dataset_freiburg1_xyz/rgb.txt --poses=data/rgbd_dataset_freiburg1_xyz/groundtruth.txt --camera=config/camera_tum_fr1.yaml --mapping=config/mapping.yaml --output=results/fr1_xyz_mapping_run1 --max-frames=300 --display=0
```

全部参数使用 `--key=value`。路径包含空格时把整个参数放进双引号。

| 参数 | 含义 |
|---|---|
| images | TUM RGB 索引，图像路径相对于该索引所在目录 |
| poses | `timestamp tx ty tz qx qy qz qw`，相机到世界，外部位姿 scale=1 |
| camera | OpenCV YAML，必须含标定尺寸、double 3×3 K 和 5 个畸变系数 |
| mapping | 建图 YAML，默认 config/mapping.yaml，七个已有参数都必须存在 |
| output | 新输出目录，拒绝覆盖已有目录 |
| max-frames | 处理的已关联帧数，0 为不限，默认 0 |
| max-seeds | 每个关键帧候选上限，默认 2000 |
| max-dt | 位姿插值两端距图像时间的最大秒数，默认 0.02；不外推 |
| display | 0 无窗口（默认），1 显示窗口 |
| cloud-color | depth（CLI 默认）按深度着色；gray 按参考灰度着色 |
| color-min-depth / color-max-depth | 点云固定颜色区间，默认 1/rho_max 至 1/rho_min；单位与输入平移一致 |

图像尺寸必须与标定一致，不静默缩放。每帧都用 Camera::undistort 处理，建图使用
Camera::rectifiedK。位姿平移线性插值、旋转 slerp，非单调时间戳/非单位四元数拒绝。
若图像索引内部文件名含空格，当前 TUM 文本解析器不支持。

退出码：0 成功且有收敛点；1 参数/文件/数据错误；2 流程完成但无收敛点。
有点云只表示产生输出，不表示满足真实场景精度或实时性验收。

## 输出与窗口

- map.ply：ASCII 点云，只有 valid=1 且 sigma/rho ≤0.25，支持深度或参考灰度颜色；含跨关键帧重复观测。
- frames.csv：逐帧 seed/match/fusion/converged、有效像素/总像素、收敛像素/总像素和建图毫秒。
- seed_records.csv：逐候选记录 ID、种子 ID、父记录 ID、关键帧序号、像素、搜索/匹配/融合次数及最终 rho/sigma/valid。
- keyframe_N.yml.gz：rho、sigma、valid、K、T_wc、scale、timestamp，可独立复查。
- keyframe_N_depth.png：黑色无效、灰色未收敛、其余按固定深度区间着色。
- cloud.png、trajectory.png：第一关键帧视角点云快照、世界 X-Z 轨迹图。
- summary.txt：模式、输入来源、帧数、关键帧数、收敛点数、候选/传播/匹配统计、颜色区间及耗时。

颜色深度为宿主关键帧 `scale/rho`，不是世界 Z 或观察相机深度。PLY、cloud.png 和
点云窗口共用颜色；改变视角不改变颜色。超出颜色区间的点仅钳制颜色，不删点。
深度图 PNG 仍按宿主局部 `1/rho` 着色，黑色无效、灰色未收敛。后端 Sim3 修正后
须重新提取点云，位置和深度颜色都会使用最新关键帧尺度。

`candidate_records` 包含全部入选记录（含传播、未收敛和失效）；`unique_seeds`
按首次建立种子计数，`propagated_records` 单独计数。`matched_records` 是至少匹配
一次的记录数，`matched_unique_seeds` 按继承链去重，`match_events` 是所有成功匹配
次数，`repeat_match_events = match_events - matched_unique_seeds`。这些都不等于
物理空间去重点数。逐种子总次数可把 CSV 按 seed_id 分组求和。

窗口模式显示当前图像、深度、点云、轨迹；A/D 改变观察朝向，W/S 前后移动观察位置，
R 复位，ESC 提前结束并保存。窗口控制仅影响观察相机，不改变地图或输入位姿。
窗口模式已在 Windows 完成 30 帧烟雾测试；键盘交互与 CloudCompare 导入仍需人工验证。

`mapping_ms` 不包括图像读取、去畸变、显示和导出，不可当作整机 FPS。
`p95_mapping_ms` 为全部处理帧（包括初始化）的 nearest-rank P95，即排序后第
ceil(0.95N) 项；`total_mapping_ms` 是这些时间之和。`processing_wall_ms` 从逐帧
循环前至结束，包含读图/去畸变/统计及启用的 GUI；`run_wall_ms` 另外包含点云、
图片、关键帧和种子 CSV 导出，不包括启动、索引/标定加载及最后摘要写入。
真实轨迹精度应另用 A/C 的估计轨迹评测；这里不会拿输入轨迹计算“估计 ATE”。

## 可选的传感器深度评测

独立进程 `evaluate_mapping_depth` 只读取已经导出的结果，与传感器深度比较；
传感器深度不参与搜索、初始化、滤波或关键帧选择。输入位姿需以米为平移单位。
深度整型值的单位由命令显式给出，不能盲目对其他设备使用 TUM 的换算系数。

```bat
out\mapping-msvc\src\mapping\evaluate_mapping_depth.exe results/fr1_xyz_mapping_run1 data/rgbd_dataset_freiburg1_xyz/depth.txt config/camera_tum_fr1.yaml 5000 results/fr1_xyz_mapping_run1/sensor_depth_metrics.csv
```

按最近时间戳关联深度图（差不超过 0.02 秒），使用导出的 K 去畸变深度图，
采用最近邻采样，跳过传感器无效值 0。比较 `scale/rho` 与传感器光轴深度，
输出传感器覆盖数、平均/中位相对误差和 <5%/<10% 计数。指标分母仅包含有传感器
支持的收敛像素；CSV 同时记录全部收敛点数，防止忽略无深度支持的区域。
时间不同步、遮挡边缘、RGB/深度配准误差会影响结果，不等于绝对几何真值。

TUM 已配准深度再去畸变有额外限制。官方建议 ROS 默认零畸变参数；可把建图和
评测命令的 camera 都替换为 `src/mapping/examples/tum_ros_default.yaml`，并使用
新的输出目录做对照，不覆盖原项目标定。深度因子 5000 和此项建议均来自
[官方格式说明](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)。

输出文件必须不存在。返回 2 表示没有可比较深度，0 仅表示完成评测，不代表精度达标。

## 复现最终预算对比与查看深度色

下面是 Windows CMD 直接执行的命令（不是 PowerShell）。每个 for 使用单个 `%B`；
如果另存为 .bat 文件，应改成 `%%B`。输出 `_rerun` 目录须尚不存在。
同一组三次建图顺序运行，之后独立读取传感器深度评测：

```bat
for %B in (2000 5000 10000) do out\mapping-msvc\src\mapping\map_from_poses.exe --images=data/rgbd_dataset_freiburg1_xyz/rgb.txt --poses=data/rgbd_dataset_freiburg1_xyz/groundtruth.txt --camera=src/mapping/examples/tum_ros_default.yaml --mapping=config/mapping.yaml --output=results/fr1_xyz_budget_%B_rerun --max-frames=300 --max-seeds=%B --max-dt=0.02 --display=0 --cloud-color=depth --color-min-depth=0.2 --color-max-depth=20
for %B in (2000 5000 10000) do out\mapping-msvc\src\mapping\evaluate_mapping_depth.exe results/fr1_xyz_budget_%B_rerun data/rgbd_dataset_freiburg1_xyz/depth.txt src/mapping/examples/tum_ros_default.yaml 5000 results/fr1_xyz_budget_%B_rerun/sensor_depth_metrics.csv
```

人工查看可使用较丰富但较慢的 10000 预算，把**颜色**区间改为 [0.2,5] 以增强室内
场景的色差。此处只改显示色表区间，不改候选、匹配或收敛标准，也不会增加点数：

```bat
cd /d E:\Projects\semi-dense_SLAM
set "PATH=E:\Tools\opencv\build\x64\vc16\bin;%PATH%"
out\mapping-msvc\src\mapping\map_from_poses.exe --images=data/rgbd_dataset_freiburg1_xyz/rgb.txt --poses=data/rgbd_dataset_freiburg1_xyz/groundtruth.txt --camera=src/mapping/examples/tum_ros_default.yaml --mapping=config/mapping.yaml --output=results/fr1_xyz_depth_view --max-frames=300 --max-seeds=10000 --display=1 --cloud-color=depth --color-min-depth=0.2 --color-max-depth=5
```

若希望灰度显示及灰度 PLY，把最后命令的 `--cloud-color=depth` 改成
`--cloud-color=gray`，同时改用 `--output=results/fr1_xyz_gray_view`。每次重跑必须换
新输出目录。窗口在处理完成后关闭；PNG 和 PLY 留在输出目录，A/D、W/S、R、ESC
需要先聚焦 OpenCV 窗口，程序不提供结束后的常驻交互查看器。
