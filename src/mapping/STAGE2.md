# B 第二阶段：接口适配与集成验证

## 1. 基线、分支和交付范围

核查日期：2026-12-22。先执行 fetch，再依据实际对象和文件检查，而不是沿用旧文档。
本文的分支/未提交状态是验证完成时的快照；后续交付提交与 PR 状态以 Git/GitHub 为准。

| 项目 | 实际结果 |
|---|---|
| 原工作区分支 / HEAD | feat/mapping / 3624b82，原工作区干净且保留 |
| origin/feat/mapping | 0f57d0e；3624b82 尚未推送，远程分支均不包含该提交 |
| origin/integration | 749e8bfdcb23e8985afe12ddb9f370d747018b51，2026-12-19 |
| origin/feat/frontend | 713253c，仅预处理/标定/预览，无真实 DirectTracker |
| origin/feat/backend / origin/main | 32429ab / be043b1 |
| feat/mapping 与 integration 的共同祖先 | 32429ab |
| 两侧独有提交数 | feat/mapping 4，integration 2 |
| 本轮开发位置 | 独立 detached worktree，HEAD=749e8bf |
| 提交操作 | 未执行 commit、push、merge、rebase；未改远程 integration/main |

integration 的 c102fb8 已迁入 B 前三次算法提交对应代码，但不是按原提交历史合并。
对比 0f57d0e 与 integration 的 mapping 和三项原始测试，只有 mapper.h/mapper.cpp
因 C 的 initialize 钩子而不同。integration 不含 3624b82 的真实 Mapper、传播、
关键帧、viz、独立 CLI 及后续统计成果。本轮把 0f57d0e→3624b82 的 **B 范围补丁**
经 git apply --check 后应用到新 worktree，再做接口适配，没有正式合并或 cherry-pick。

只读 git merge-tree 预演发现旧 feat/mapping 直接合入 integration 会在以下四个
文件出现冲突区段：depth_filter.h、depth_filter.cpp、src/mapping/CMakeLists.txt、
src/mapping/README.md。原因是算法组件已被独立迁入，后续修改形成 add/add 或内容
冲突。建议以后从 integration 建交付分支提交本 worktree 的 B 差异，保留 C 的
Mapper::initialize 和 A/C 的新文件，避免重新合入重复实现。未在正式分支解决合并。

## 2. 最新交接说明第 4 节逐项落实

| 要求 | 本轮状态与证据 |
|---|---|
| 4.1 构造注入 K/MappingParams | 已实现委托构造，semi_dense_mapper.h:56、.cpp:26 |
| 4.1 覆盖 initialize | 已实现 SE3 override，复用 Sim3 初始化；.h:59、.cpp:29 |
| 4.1 极线搜索与深度观测 | 复用既有 searchEpipolar/estimateDepthObservation，未重写 |
| 4.1 概率滤波、单调观测编号 | 复用每像素 DepthFilter；重复 update/process 不增加融合 |
| 4.1 写回 rho/sigma/valid | publish 更新同一共享关键帧；首帧只有 valid=2 |
| 4.1 关键帧判定、完整字段 | 保留平移/旋转判定、传播与历史迁移；测试检查 timestamp/T_wc/scale/pyramid/depth |
| 4.1 update 不创建关键帧 | 真实 SlamSystem 先 update 后 process；普通帧更新、关键帧切换都有测试 |
| 4.1 七项配置进入算法 | mapping_config 使用全部非默认 YAML 值及非法值回归，无需修改 core 配置加载 |
| 4.1 PLY 和 transformToWorld | 深度色/灰度 PLY 均保留，新增系统级尺度修正点云验证 |
| 4.2 MockTracker 联调 | 12 帧接口烟雾测试通过；1 个首关键帧、240 个未收敛先验、0 收敛点是正确结果 |
| 4.2 有效比例和关键帧统计 | 输出候选/传播/匹配/融合/valid=1/密度及分母 |
| 4.2 外部查看器中的场景结构 | 已导出本轮真实 PLY，已检查 PNG；CloudCompare/Open3D 人工导入尚未执行 |
| 4.2 两视图与 Mapper 集成测试 | 原测试全部保留，新增真实 SlamSystem 集成与配置回归测试 |

交接中“用 MockTracker 也能生成深度图”可满足，但不能解释为零基线能恢复真实深度。
真实 DirectTracker 在本次 fetch 的 integration 及 origin/feat/frontend 中均不存在，
因此无法验证其运行兼容性，更不能宣称完整单目 SLAM 已验收。

## 3. 本轮适配与新增文件

相对本地 3624b82 的新增开发：

- include/sdslam/mapping/semi_dense_mapper.h：增加 MappingParams 构造与 SE3 initialize override。
- src/mapping/semi_dense_mapper.cpp：两个委托入口，复用原实现。
- src/mapping/CMakeLists.txt：注册 mapping_config；在 CLI 测试开关内注册 mapping_system。
- tests/test_mapping_config.cpp：七项参数加载、映射、数值等价与非法参数回归。
- tests/test_mapping_system.cpp：真实 SlamSystem + Mock/已知运动 Tracker，测试后端尺度写回及产物导出。
- src/mapping/INTEGRATION.md：按新基线重写接口与 A/C 待办。
- src/mapping/README.md、TOOLS.md、VALIDATION.md：补充新入口与第二阶段说明，旧结果明确标为历史。
- src/mapping/STAGE2.md：本轮状态、指标、命令和 PR 说明。

另外迁入 3624b82 的 28 个 B 文件，完整清单见 VALIDATION.md 的“修改文件”表。
相对 integration 的工作区合计 31 个修改/新增文件，其中 27 个尚未跟踪；
git diff --stat 只显示 4 个已有文件，必须结合 git status --untracked-files=all 审查。
没有修改 mapper.h/mapper.cpp 的冻结接口与 Mock，也没有修改 A/C 的实现或公共 CMake。

## 4. 本轮构建和测试

新 Windows 构建目录：out/msvc-stage2。MSVC 19.52.37032、Ninja、Release、OpenCV
4.11.0（vc16）、Eigen 3.4.0，SDSLAM_MAPPING_CLI_TESTS=ON，默认 Eigen BA 路径。
原仓库 build 和 out/mapping-msvc 均未重配。第一次尝试因新目录的 Eigen 复制尚未
完成而缺少头文件；完整复制后重新构建成功，没有靠修改其他成员代码处理依赖问题。

本轮所有 14 项 CTest 通过：mapping、mapping_epipolar、mapping_depth_filter、
mapping_keyframes、mapping_pipeline、mapping_config、mapping_pose_sequence、
mapping_system、mapping_cli、viz、core、backend、app、frontend。
原 11 项均保留，增加 integration 的 frontend 和本轮 2 项测试。不开启 CLI 开关时，
mapping_cli/mapping_system 不注册，符合协作规范中集成测试显式启用的约定。

证据：out/msvc-stage2/final-build-test.log、Testing/Temporary/LastTest.log。
MSVC /W3 未报告新增 warning C；未重新配置/验证可选 Ceres 路径。

## 5. 系统调用链实测

测试直接链接未经修改的 sdslam_system，采用同一纹理平面、240×160 图像。
KnownMotionTracker 只返回预设平移，每帧 0.04 单位，不从图像估计运动。平面深度
4 仅用于渲染和事后断言，未传给 Mapper；滤波初始化仍是宽先验。

| 指标 | MockTracker，12 帧 | 已知运动 Tracker，46 帧 |
|---|---:|---:|
| 关键帧 | 1 | 5 |
| 全候选记录 | 240 | 1,200 |
| 唯一种子 / 传播记录 | 240 / 0 | 332 / 868 |
| valid=1 记录 | 0 | 1,157 |
| valid=1 / 全候选 | 0% | 96.4167% |
| 收敛记录 / 全关键帧像素 | 0% | 0.602604% |
| 成功匹配总次数 / 搜索尝试数 | 0 / 0（成功率不适用） | 9,348 / 10,800 = 86.5556% |
| 至少一次匹配记录 / 全候选 | 0 / 240 | 1,170 / 1,200 = 97.5% |
| 成功匹配唯一种子 | 0 | 331 |
| 融合次数 | 0 | 9,348 |
| 正确收敛且深度误差 <5% / 全候选 | 0 / 240 | 1,157 / 1,200 = 96.4167% |

候选记录包括跨关键帧传播记录；“唯一种子”是继承链 ID，不是物理空间去重地标。
首帧 valid=2、同一个共享对象进入 Map、Tracker 收到旧参考、关键帧 ID 和字段、
普通帧更新、参考切换、迁移后的局部观测计数为 0、继承收敛状态均有断言。
每帧与独立 integrate 路径逐一比较 rho/sigma、匹配及融合总数，验证没有二次融合。
额外失败跟踪帧不增加融合、也不改变深度；这不等于已实现真实重定位。

全候选 >=80% 硬断言及原来的 >=95% 收敛精度、>=150 收敛记录均保留。
本轮双视图五种场景仍为 97/100、97/100、100/100、100/100、95/100，合计
489/500=97.8%，均以全部候选为分母。多帧原测试也重新通过 1157/1200。

模拟后端通过真实 SlamSystem::detectLoop→optimize 回调给三个关键帧写回全局
Sim3（scale=1.7，并有旋转和平移）。682 个点的最大世界坐标误差 1.25607e-15，
局部 rho/sigma 不变，重复提取不重复缩放，前后 PLY 均导出。
下一帧仍只有公共 SE3 输入，B 明确拒绝，测试捕获 logic_error 且确认没有新增融合。
因此“地图修正正确”已验证，“回环后持续运行”仍被尺度反馈接口阻塞。

## 6. 本轮重新执行的 TUM 与可视化

本轮使用新编译的 map_from_poses，重新运行 fr1_xyz 前 300 个已关联帧，预算 2000。
内参来自 B 的 tum_ros_default.yaml：640×480，fx=fy=525，cx=319.5，cy=239.5，D=0。
mapping.yaml 未改，rho=[0.05,5]、sigma_pixel=1、convergence_sigma=0.01、ZNCC=5×5、
关键帧阈值 0.1/8°；内点概率、最少观测和点云相对不确定度门限未降低。

| 指标 | 本轮实测 |
|---|---:|
| 处理帧 / 关键帧 | 300 / 23 |
| 全候选 / 唯一种子 / 传播记录 | 46,000 / 14,507 / 31,493 |
| 收敛记录 / 全候选 | 8,590 / 46,000 = 18.6739% |
| 最终关键帧集合收敛密度 | 0.121575% |
| 当前参考帧平均收敛密度 | 0.099559% |
| 成功匹配次数 / 搜索尝试 | 194,388 / 587,958 = 33.0615% |
| 至少一次匹配记录 / 全候选 | 33,393 / 46,000 = 72.5935% |
| 实际融合次数 | 183,590 |
| 传感器支持 / 全收敛记录 | 7,114 / 8,590 = 82.8172% |
| 平均 / 中位绝对相对误差 | 7.0626% / 4.1332% |
| 误差 <5% / 有传感器支持记录 | 4,205 / 7,114 = 59.1088% |
| 平均 / P95 单帧 Mapper 耗时 | 38.804 / 78.977 ms |
| 含导出的运行墙钟时间 | 15.351 s |

传感器只在独立评测进程中使用：按最近时间差 <=0.02 秒匹配，uint16/5000，零值
无效；比较光轴深度 scale/rho，平均值与中位数按全部受支持记录计算。全部关键帧
均有深度时间匹配。图像噪声、RGB-D 配准和不同步会影响误差；无传感器支持区域
不能断言正确。点云含跨帧重复记录，仍然稀疏，未达到实景 80% 点误差 <5%。

这仍是给定真值位姿的独立建图，不是 SlamSystem + DirectTracker 自主 SLAM。
没有使用此前 10000 预算的历史结果代替本轮验证，也没有用输入轨迹报告估计 ATE。
单次耗时含系统调度噪声，Mapper 耗时不包含前端/后端，不能作为整机 FPS。

另外重新运行 display=1 的 TUM 前 30 帧烟雾测试，正常退出，2 个关键帧、400 个点，
位于 results/stage2_gui_smoke。窗口路径已执行，键盘交互未人工验证。
CloudCompare 默认安装路径未发现程序，也未运行 Open3D；不声称外部查看器验收通过。

## 7. Windows 命令与 PLY 路径

本次 worktree 的 Windows 路径为 E:\\Projects\\semi-dense_SLAM-b-stage2。
它由 WSL Git 创建，Git 操作应从 WSL 执行；Windows 终端用于编译和运行。
以下在 Windows CMD 中逐条执行，不要在 PowerShell 直接使用 set/cd /d 语法。

```bat
call "D:\vs2022产品\VC\Auxiliary\Build\vcvars64.bat"
cd /d E:\Projects\semi-dense_SLAM-b-stage2
set "PATH=E:\Tools\opencv\build\x64\vc16\bin;%PATH%"
cmake --build out/msvc-stage2 --parallel 4
ctest --test-dir out/msvc-stage2 --output-on-failure
```

若创建全新构建目录，先配置（Eigen 可按本轮方式完整复制后再构建）：

```bat
cmake -S . -B out/msvc-stage2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=E:/Tools/opencv/build -DOpenCV_ARCH=x64 -DOpenCV_RUNTIME=vc16 -DSDSLAM_MAPPING_CLI_TESTS=ON
```

查看本轮关键帧建图窗口，并输出另一份新结果：

```bat
out\msvc-stage2\src\mapping\map_from_poses.exe --images=../semi-dense_SLAM/data/rgbd_dataset_freiburg1_xyz/rgb.txt --poses=../semi-dense_SLAM/data/rgbd_dataset_freiburg1_xyz/groundtruth.txt --camera=src/mapping/examples/tum_ros_default.yaml --mapping=config/mapping.yaml --output=results/stage2_manual_view --max-frames=300 --max-seeds=2000 --display=1 --cloud-color=depth --color-min-depth=0.2 --color-max-depth=5
```

输出目录必须不存在；每次重跑换新目录。灰度色改为 --cloud-color=gray。聚焦窗口后
A/D 改朝向、W/S 移动观察位置、R 重置、Esc 提前结束并保存；处理结束窗口自动关闭。

已存在的实际文件，无需重跑：

```text
E:\Projects\semi-dense_SLAM-b-stage2\results\stage2_tum_300\map.ply
E:\Projects\semi-dense_SLAM-b-stage2\out\msvc-stage2\mapping_system_artifacts\synthetic_depth.ply
E:\Projects\semi-dense_SLAM-b-stage2\out\msvc-stage2\mapping_system_artifacts\synthetic_gray.ply
E:\Projects\semi-dense_SLAM-b-stage2\out\msvc-stage2\mapping_system_artifacts\loop_before.ply
E:\Projects\semi-dense_SLAM-b-stage2\out\msvc-stage2\mapping_system_artifacts\loop_after.ply
```

安装 CloudCompare 后，将其实际路径赋给 CC_EXE，再运行；这里是默认安装路径示例：

```bat
set "CC_EXE=C:\Program Files\CloudCompare\CloudCompare.exe"
"%CC_EXE%" "E:\Projects\semi-dense_SLAM-b-stage2\results\stage2_tum_300\map.ply"
"%CC_EXE%" "E:\Projects\semi-dense_SLAM-b-stage2\out\msvc-stage2\mapping_system_artifacts\loop_before.ply" "E:\Projects\semi-dense_SLAM-b-stage2\out\msvc-stage2\mapping_system_artifacts\loop_after.ply"
```

已安装 Open3D 的 Python 环境也可执行：

```bat
python -c "import open3d as o; p=o.io.read_point_cloud('E:/Projects/semi-dense_SLAM-b-stage2/results/stage2_tum_300/map.ply'); print(p); o.visualization.draw_geometries([p])"
```

## 8. PR 条件与未完成项

具备发起 **B 模块独立实现 + integration 接口适配** PR 的代码与测试条件；不具备
宣布主程序真实单目 SLAM 完成的条件。建议从 integration 建新交付分支提交本 worktree
差异，由 C 审查后接线。当前无新提交、无 PR、无推送，原分支保持不动。

A 待办：真实 DirectTracker、两视图启动/失败恢复、有效投影覆盖率的明确分母、
统一参考/当前图的预处理和局部尺度约定。C 待办：主程序配置/有效 K 接线、每帧
去畸变、valid=1 后端门限、尺度反馈与异常处理、覆盖率传递、字段同步和完整实机
验收。源码依据与建议见 INTEGRATION.md；本轮没有擅自修改这些接口。

尚未验收：真实 Tracker 联调、闭环后持续跟踪、真实回环地图质量、CloudCompare/
Open3D 人工导入、手机/室外、完整系统 ATE/RPE 与 >=20 FPS、可选 Ceres 构建。

建议 commit message：

```text
feat(mapping): 适配 integration 首帧接口并完成真实建图集成验证
```

建议 PR 标题：`接入真实 SemiDenseMapper 首帧初始化、配置与系统调用链验证`

建议 PR 描述：

> integration 目前只有建图算法组件，默认 Mapper 首帧仍生成常数收敛深度。本 PR
> 迁入 B 已完成的关键帧/传播、真实 Mapper、独立建图及 viz，并覆盖冻结的 SE3
> initialize 接口，使 SlamSystem 与 Mapper 共享真实候选/滤波状态。构造函数接收
> 有效 K 和 MappingParams，原 Mock 与算法测试全部保留。
>
> 新增七参数 YAML 回归和真实 SlamSystem 集成测试，覆盖零基线、已知运动、去重、
> 关键帧迁移、LOST 不积分及模拟回环尺度写回。Windows MSVC Release 全部 14 项
> 测试通过，合成全候选 1157/1200 达标；本轮 TUM 给定位姿 300 帧导出 8590 条记录。
>
> 不修改 A/C 实现或主程序接线。DirectTracker、冷启动、覆盖率/尺度反馈和后端
> valid=1 消费仍需 A/C 完成；本 PR 不代表完整单目 SLAM 或真实回环性能已经验收。
