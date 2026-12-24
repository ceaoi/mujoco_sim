# MuJoCo Sim

`mujoco_sim` 用于把训练得到的 ONNX 运动策略部署到 MuJoCo，并通过 Xbox 类手柄实时控制机器人。当前包含 M20、ZB02W、XG 三类轮足机器人，以及 WH044X 四轮转向底盘；M20 和 ZB02W 均提供平地、粗糙地形入口，ZB02W 还提供多模式 GRU MoE、student 策略和深度相机入口，XG 提供 student 策略入口。

仿真启动时会把机器人模型、弹丸模型以及可选地形合并成 `tmp_merged.xml`，随后以 MuJoCo 仿真步长运行。控制器每隔 `control_decimation` 个仿真步更新一次；当前入口的控制周期均为 20 ms（50 Hz）。

## 支持的入口

| `--filename` | 机器人 / 场景 | 配置类 | 控制方式 |
|---|---|---|---|
| `m20_flat` | M20 / 平地 | `M20FlatConfig` | RNN ONNX 策略；腿位置 PD + 轮速度 PD |
| `m20_rough` | M20 / 台阶地形 | `M20RoughConfig` | RNN ONNX 策略；额外合并 `rough_stairs.xml` |
| `zb02w_flat` | ZB02W / 平地 | `Zb02wFlatConfig` | RNN ONNX 策略；腿位置 PD + 轮速度 PD |
| `zb02w_rough` | ZB02W / 台阶地形 | `Zb02wRoughConfig` | RNN ONNX 策略；额外合并 `rough_stairs.xml` |
| `zb02w_gyrate` | ZB02W / 平地多模式 | `Zb02wGyrateConfig` | GRU 编码的 residual MoE 策略；X / Y / B 选择 mode |
| `zg_gyrate` | ZG / 平地多模式 | `ZgGyrateConfig` | 无状态 MixActor；50 维 policy + 3 维 mode，X / Y / B 切换 |
| `zb02w_upright` | ZB02W / 平地起身多模式 | `Zb02wUprightConfig` | 双 GRU residual MoE 策略；X / Y / B 选择 mode |
| `zb02w_ts` | ZB02W / 台阶地形 | `Zb02wTsConfig` | student RNN ONNX 策略；启用轮子静止 PID |
| `zb02w_depth` | ZB02W / 台阶地形 | `Zb02wDepthConfig` | TS 控制逻辑；固定式 64×36 深度相机和 Matplotlib 预览 |
| `xg_ts_gait` | XG / 台阶地形 | `XgTsGaitConfig` | 55 维 student RNN；53 维本体观测 + 2 维 gait phase |
| `xg_fall_rec` | XG / 四类跌倒恢复地形 | `XgFallRecConfig` | 50 维 LSTM student；Y 激活，reset 后零力矩自由下落 |
| `zg_fall_rec` | ZG / 四类跌倒恢复地形 | `ZgFallRecConfig` | 50 维 LSTM student；ZG PD 与力矩上限，Y 激活 |
| `zg_ts_gait` | ZG / 台阶地形 | `ZgTsGaitConfig` | 55 维 student RNN；gait 重置时 sin/cos 均为零 |
| `wh044x` | WH044X / 平地 | `Wh044xConfig` | C++ `chassis` 运动学解算；直接写入转向和轮速 actuator control |

## 工作区与外部资源

配置类使用 `pathlib.Path` 根据 `mujoco_sim` 和项目根目录直接构造绝对路径。默认配置依赖如下工作区布局：

```text
projLab/
├── xg_lab/
│   ├── mujoco_sim/                         # 本项目
│   ├── logs/rsl_rl/.../policy.onnx         # M20 / ZB02W / XG 导出的策略
│   ├── source/.../zb02w/mjcf/mjcf/zb02w.xml
│   ├── robots/wh044x/mjcf/wh044x_generated.xml  # WH044X，需另行提供
│   └── build/chassis*.so                   # WH044X C++ Python 扩展，需另行构建
└── wl_loco/wl_loco/assets/robots/xg/mjcf/mjcf/xg.xml
```

- M20 的 MJCF 和 mesh 已包含在 `mujoco_sim/robots/M20_mjcf/`。
- ZB02W 的 MJCF 默认从主工作区的 `source/` 目录读取。
- XG 的 MJCF 默认从相邻 `wl_loco` 仓库读取。`xg_ts_gait` 在临时目录合并 XML，支持外部资源只读；旧入口仍会在机器人目录生成 `tmp_merged.xml`。
- M20、ZB02W、XG 的 ONNX 策略默认从主工作区的 `logs/rsl_rl/` 读取；`xg_ts_gait` 需要先导出 `logs/rsl_rl/xg_student/1_exported/policy.onnx`。
- WH044X 还要求 `Wh044xConfig` 中的 `xml_path` 和 `chassis_build_dir` 指向有效资源。

如果本地目录不同，请继承对应配置类并覆盖 `policy_path`、`xml_path`、`terrain_xml_path` 或 `chassis_build_dir`。除 `xg_ts_gait`、`zg_ts_gait`、`xg_fall_rec`、`zg_fall_rec` 和 `zg_gyrate` 外，机器人 XML 所在目录必须可写，因为启动时会在该目录生成临时的 `tmp_merged.xml`。

## 安装

建议使用 Python 3.10，并在项目根目录执行：

```bash
conda create -n ms python=3.10 -y
conda activate ms
pip install -r mujoco_sim/requirements.txt
```

基础依赖包括 `mujoco>=3.9.0`、`numpy`、`onnxruntime`、`pygame`、`matplotlib` 和 `mjviser`。MuJoCo 3.9 提供左上角 Base 状态 HUD 和深度离屏渲染使用的接口；mjviser/Viser 用于远程 Web 可视化。此外还需要准备：

- PlotJuggler 遥测（可选）：需要发送调试数据时安装 [`data_vis`](https://github.com/ceaoi/data_vis)。未开启遥测时不会导入该包；开启但包或 UDP socket 不可用时会告警并自动关闭遥测，不影响仿真继续运行。
- WH044X：编译可被 Python 导入的 `chassis` 扩展，并更新 `chassis_build_dir`。
- MuJoCo viewer 需要图形显示环境；手柄默认按 Linux 下常见的 Xbox 类控制器映射读取。

## 运行

以下命令均从项目根目录（"mujoco_sim/.."）执行：

```bash
# M20
python mujoco_sim/run_script.py --filename=m20_flat
python mujoco_sim/run_script.py --filename=m20_rough

# ZB02W
python mujoco_sim/run_script.py --filename=zb02w_flat
python mujoco_sim/run_script.py --filename=zb02w_rough
python mujoco_sim/run_script.py --filename=zb02w_gyrate
python mujoco_sim/run_script.py --filename=zb02w_upright
python mujoco_sim/run_script.py --filename=zb02w_ts
python mujoco_sim/run_script.py --filename=zb02w_depth

# XG
python mujoco_sim/run_script.py --filename=xg_ts_gait
conda run -n xg_lab python mujoco_sim/run_script.py --filename=xg_ts_gait
uv run python mujoco_sim/run_script.py --filename=xg_fall_rec

# ZG
uv run python mujoco_sim/run_script.py --filename=zg_ts_gait
uv run python mujoco_sim/run_script.py --filename=zg_fall_rec

# WH044X（需要外部模型和 chassis 扩展）
python mujoco_sim/run_script.py --filename=wh044x
```

`--filename` 可以省略 `.py`。入口只会从 `mujoco_sim/scripts/` 中查找脚本，不接受任意文件路径。

### XG / ZG 跌倒恢复学生

从工作区根目录运行：

```bash
uv run python mujoco_sim/run_script.py --filename=xg_fall_rec
uv run python mujoco_sim/run_script.py --filename=zg_fall_rec
```

`XgFallRecConfig` 默认读取 `logs/rsl_rl/xg_fall_rec_s/1_exported/policy.onnx`，以及
`wl_locox/wl_loco/assets/robots/xg/mjcf/mjcf/xg.xml`。ONNX 输入为 `policy_obs: [1, 50]`、
`h_in/c_in: [3, 1, 256]`，输出为 `actions: [1, 16]` 和下一步循环状态。50 维观测依次为角速度、
投影重力、12 个腿关节相对角度、12 个腿关节速度、4 个轮速度、上一帧 16 维原始动作；不含 command。
策略周期为 20 ms，腿位置 PD / 轮速度 PD 输出分别限制为 ±65 / ±25 N·m，关闭额外轮子静止 PID。

ZG 使用 `uv run python mujoco_sim/run_script.py --filename=zg_fall_rec`，配置类为 `ZgFallRecConfig`。
默认加载 `logs/rsl_rl/zg_fall_rec_s/1_exported/policy.onnx` 和
`wl_locox/wl_loco/assets/robots/zg/mjcf/mjcf/zb02w.xml`，复用以下地形和交互流程。
ZG 腿位置 PD 为 `Kp=160, Kd=3`，轮速度 PD 为 `Kp=0, Kd=0.5`；力矩分别限制为
±185 / ±25 N·m。仿真步长为 0.0005 s，40 步执行一次策略，保持 20 ms 控制周期。
ONNX 输入输出与上面的 50 维接口相同，不接收 enable；停用期间跳过推理、保持零力矩和零 LSTM 状态。
ZG 沿用现有 ZG 关节映射和默认关节角，腿位置／轮速度动作缩放分别为 0.5 / 20.0。
两种入口均将腿位置目标裁剪至 ±10 rad、轮速度目标裁剪至 ±200 rad/s，
再对轮速度应用 0.01 rad/s 的连续死区；不生成 command 或 gait 观测，停车 PID 关闭。

| 操作 | 行为 |
|---|---|
| Y 上升沿 | 激活恢复策略；再次按 Y 保持激活 |
| L2 上升沿 | 在选中地形重新随机出生，关闭策略 |
| 十字键左 / 右上升沿 | 循环切换平地 → 楼梯 → box → 斜坡，立即重新出生并关闭策略 |
| R2 / A | 保留相机跟随切换 / 发射弹丸 |
| 摇杆 | 不产生运动指令 |

启动时选中平地并随机出生。每次出生随机采样区域内 x/y（保留 1 m 边缘余量）、完整范围的 roll/pitch/yaw，
以及默认腿角度 ±2.5 rad 的偏移（裁剪到 MJCF 限位）；轮角度和所有初始速度为零。
根据随机姿态下碰撞几何的保守包围范围，把机器人最低处放在覆盖范围内最高地形表面上方至少 0.1 m，随后自由下落。
reset 清空观测、动作和 LSTM 状态。策略关闭期间跳过 ONNX 推理，全部 actuator 持续零力矩。
reset 或地形切换优先于同帧 Y；必须松开并重新按 Y 才能激活。

四块固定的 8×8 m 地形按 10 m 间距排列为 2×2：平地中心 `(0, 0)`，楼梯 `(10, 0)`，
box `(10, 10)`，斜坡 `(0, 10)`。统一采用参考地形难度 0.5：正楼梯高 0.15 m、宽 0.24 m，
中央平台约 3 m；box 网格宽 0.45 m、高度范围 ±0.175 m、中央 2 m 平台，地形随机种子固定为 42；
正金字塔坡使用原生 MuJoCo heightfield，坡度参数 0.275、中央平台 2 m、边框 0.25 m、
水平采样 0.1 m、垂直量化 0.005 m。场景在临时目录合并，mesh 路径转为绝对路径，
不修改机器人或原始地形 XML；原无限地面替换为 z=-1 m 的外围接地面，保留 box 负高度表面。
reset 不重新生成地形，也不切换难度。

原生 HUD、远程查看器和遥测显示选中地形、机器人 base 实时所在区域（区域外为 `outside`）及策略激活状态。
远程模式通过 `XgFallRecConfig(remote_enabled=True)` 或 `ZgFallRecConfig(remote_enabled=True)` 使用现有 SSH / Web 查看流程。
手柄十字键读取 pygame hat 0，无 hat 的设备会明确提示不支持。
远程手柄协议已升级到 **v2**，完整状态新增 `DPadLeft/DPadRight`；客户端与服务端必须一起更新，旧协议会被拒绝。

### ZG 两维 gait phase 学生

`zg_ts_gait` 使用 `ZgTsGaitConfig`，继承 XG gait 部署流程，默认加载：

- 机器人：`wl_loco/wl_loco/assets/robots/zg/mjcf/mjcf/zb02w.xml`。
- 学生策略：`logs/rsl_rl/zg_student/1_exported/policy.onnx`。
- 地形：`mujoco_sim/assets/terrains/rough_stairs.xml`。

模型和地形在临时目录合并，加载完成即清理，不修改原始机器人 XML。
策略接口为 `policy_obs (1,55)`、`h_in/c_in (3,1,256)`，输出
`actions (1,16)`、`h_out/c_out (3,1,256)`。观测顺序为
`[policy(53), sin(2πt/T), cos(2πt/T)]`，最后两维不减 `0.5`。

ZG 的 gait 周期为 `0.36 s`，策略周期为 `20 ms`（仿真步长 `0.0005 s`，
decimation `40`）；腿部位置 PD 为 `160 / 3`，轮速 PD 为 `0 / 0.5`，
仿真重置高度为 `0.62 m`。`ZgTsGaitConfig` 直接继承公共 `WheelLeggedConfig`，
独立定义 ZG 的关节映射、动作缩放、手柄、停车 PID 和 gait 参数；停车 PID 默认关闭。
远程连接与遥测使用公共基类默认值，修改 XG 配置不会改变 ZG 参数。
如果根目录 uv 环境尚未安装手柄依赖，可使用
`uv run --with pygame python mujoco_sim/run_script.py --filename=zg_ts_gait` 临时补齐依赖后启动。

gait 使用整数 `walk_mode`，按训练端三态设计加入部署侧运动触发：

| 模式 | 判定 |
|---|---|
| `1` | `abs(cmd_y) > 0.01`、转向且 `abs(cmd_x) < 2.0`、`abs(COM vy) > 0.75 m/s`，或任一额外运动触发成立 |
| `2` | 不满足 mode 1，且转向指令 `abs(cmd_yaw) > 0.01` |
| `0` | 其余情况 |

额外运动触发保留为 `abs(COM ay) > 5.0 m/s²`、`abs(wx) > 0.5 rad/s` 或
`abs(wz) > 0.5 rad/s`；pitch 角速度不触发。mode 1 优先，因此高速转向在运动触发时
仍进入 mode 1，否则进入 mode 2。COM 线速度和加速度都转换到机体坐标系后使用。
`gait_lateral_velocity_threshold=0.75`、`gait_turning_speed_threshold=2.0` 可在 ZG 配置中调整。

mode 1 持续推进时钟；mode 0、2 在旧时钟 `<= dt` 时将时钟和相位置零，
否则先推进并对周期取余，完成当前周期后停止。初始状态和显式重置为 mode 0，输出 `[0,0]`。
运行中自然绕回零点时 cos 保持为 1。相位更新与训练端一致，额外加速度/角速度触发为部署侧扩展。

首次策略调用读取重置相位；后续每个已完成控制区间只更新一次 gait，使用该区间的指令，
再读取新指令并执行下一次策略推理。重复读取观测不推进时钟，仿真重置同时清空 gait 和 LSTM 状态。
现有 `xg_ts_gait` 的触发和重置行为保持原样。

### XG 两维 gait phase 学生

`xg_ts_gait` 直接继承共享的 `Zb02wFlatDeploy` 控制和观测组装，默认加载
`logs/rsl_rl/xg_student/1_exported/policy.onnx`。启动时检查 ONNX 接口：
`policy_obs (1,55)`、`h_in/c_in (3,1,256)`，输出
`actions (1,16)`、`h_out/c_out (3,1,256)`。

`XgTsGaitConfig` 是 XG 配置基类，提供默认关节姿态、20 ms 控制周期、
RNN 接口和固定 3.125 Hz 步频。`XgFlatConfig` 继承它，覆盖平地策略路径、
地形、默认关节姿态、前馈模式和固定 2.5 Hz 步频。

55 维输入按 `[policy(53), sin(2π*clock), cos(2π*clock)]` 排列。
XG/ZG 共用 `CommandGaitPhaseGenerator`，使用归一化 float32 时钟，
由横向和转向命令决定步态模式，不使用加速度或角速度触发。
复位与停止归零后的相位均为 `[0,0]`，运行中自然绕回零点时为 `[0,1]`。
首次策略调用读取复位相位，此后每个完成周期使用上一周期命令推进一次时钟，
重复读取观测不推进时钟。重置同时清空步态和 LSTM 状态。

无窗口、无真实手柄的真实 ONNX 冒烟验证（500 控制周期，10 秒）可执行：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl conda run -n xg_lab python -m pytest -q -s \
  mujoco_sim/test/test_xg_ts_gait.py::test_real_model_runs_500_control_intervals_headless
```

该测试覆盖静止、前进、侧移、转向及停车指令，检查输入和仿真结果有限，
用于验证部署链路，不作为策略运动性能验收。

### 运行前检查

1. 确认所选配置类中的模型、策略和地形路径存在。
2. 连接索引为 0 的手柄；未连接时仿真仍会尝试运行，但速度指令保持为零并持续输出警告。
3. 如手柄映射不正确，先运行下面的诊断命令查看轴和按键：

```bash
python -m mujoco_sim.utils.gamepad_pygame --index 0 --hz 20
```

## Base 状态 HUD

使用原生 MuJoCo viewer 时，所有继承 `MujocoDeploy` 的入口都会在界面左上角显示 Base 状态，无需增加额外配置。远程 mjviser 模式不显示该原生 HUD。默认 Base 是合并模型中第一个 `<freejoint/>` 所属的 body；当前 M20、ZB02W、XG 和 WH044X 均先合并机器人、再合并弹丸，因此会选择机器人 Base，而不是弹丸的 free joint。

HUD 以固定 20 Hz 刷新，数值保留三位小数；相机和 viewer 画面同步仍保持原有频率。当前 `simulation_dt=0.0005 s` 时，每 100 个仿真步更新一次 HUD。显示字段如下：

| 字段 | 坐标系 | 单位 | 含义 |
|---|---|---|---|
| `z_world` | 世界系 | m | Base 原点的 Z 坐标 |
| `yaw_world` | 世界系 | rad | Base 按 ZYX 欧拉角定义的 yaw，范围为 `[-π, π]` |
| `omega_base` | Base 系 | rad/s | Base 三维角速度 `[x, y, z]`；MuJoCo free-joint 原生角速度 |
| `velocity_base` | Base 系 | m/s | Base 三维线速度 `[x, y, z]`；由 free-joint 世界系线速度旋转到 Base 系 |

界面使用 SI 单位：位置为米、角度为弧度、线速度为米每秒、角速度为弧度每秒。模型必须包含至少一个 free joint；如果没有，初始化会明确报错，因为无法按默认规则确定浮动 Base。

## 手柄操作

| 输入 | 功能 |
|---|---|
| 左摇杆 Y | 前后速度 `vx` |
| 左摇杆 X | 横向速度 `vy` |
| 右摇杆 X | 偏航角速度 `yaw` |
| L2 | 重置仿真和控制器状态 |
| R2 | 切换跟随 / 固定相机 |
| A | 从机器人周围生成一个以 6 m/s 撞向机体的弹丸 |
| X | `zb02w_gyrate` / `zb02w_upright`：选择 mode 0 |
| Y | `zb02w_gyrate` / `zb02w_upright`：选择 mode 1 |
| B | `zb02w_gyrate` / `zb02w_upright`：选择 mode 2 |
| R1 | 仅 WH044X：在 3 个 chassis 模式间循环切换 |

实际速度范围由对应配置的 `cmd_range` 决定。M20 和 ZB02W 还会按 `max_command_rate` 对指令变化率限幅。

默认 pygame 映射位于 `utils/gamepad_pygame.py`。不同手柄或操作系统的轴编号可能不同，需要调整 `axis_map` / `button_map`。

### SSH 远程操作与 Web 可视化

远程模式使用 TCP 端口 `5555` 接收本地物理手柄状态，并在 `8080` 启动 mjviser Web 服务。两个服务默认只监听远端回环地址。先把目标入口创建配置的代码改为启用统一远程模式：

```python
config = Zb02wRoughConfig(remote_enabled=True)
deploy = Zb02wRoughDeploy(config)
```

然后在本地建立 SSH 隧道，并在打开的远端 shell 中启动仿真：

```bash
ssh \
    -L 5555:127.0.0.1:5555 \
    -L 28080:127.0.0.1:28080 \
    user@server

python mujoco_sim/run_script.py --filename=zb02w_rough
```

最后在本地另一个终端启动统一客户端。它会持续发送手柄状态，等待 SSH 转发后的 Web 服务可用，并自动打开 `http://127.0.0.1:8080`：

```bash
python mujoco_sim/remote_client.py \
    --host 127.0.0.1 \
    --gamepad-port 5555 \
    --viewer-port 8080 \
    --index 0 \
    --hz 50
```

`remote_client.py` 不需要 `--filename` 或本地 XML：模型与实时状态由远端仿真直接交给 mjviser，再由浏览器通过 HTTP/WebSocket 接收。无图形桌面或不希望自动打开浏览器时增加 `--no-browser`，然后手动访问上述 URL。

远端通过 `run_script.py` 启动时，如果进程没有 `DISPLAY` 且未显式设置 `MUJOCO_GL`，入口会在导入 MuJoCo 前自动选择 `MUJOCO_GL=egl`。因此 `zb02w_depth` 的离屏深度渲染无需再在命令前手动添加该环境变量；已有的显式 `MUJOCO_GL` 设置不会被覆盖。

发送内容是完整手柄状态，不仅包含三维速度指令，还包含 L2/R2、A/B/X/Y、L1/R1、DPadLeft/DPadRight（协议 v2），因此重置、相机跟随、弹丸、地形切换、gyrate mode 和 WH044X chassis mode 均可远程操作。客户端与服务端需一起更新。Web 场景以 30 Hz 更新，并提供相机、显示图层、接触和几何选项，但不从浏览器暂停、单步或重置仿真。手柄 TCP 断开时远端会保持最后收到的状态并等待客户端重连，不会自动归零；运动中的机器人可能因此继续运动。

Viser 在端口被占用时会尝试其他端口，但远程模式要求实际端口必须与 `remote_viewer_port` 一致，否则会停止 Web 服务并报错，避免与固定 SSH 隧道失配。

## 核心流程

```text
run_script.py
└── scripts/<filename>.py
    └── MujocoDeploy.run()
        ├── 本地模式：原生 MuJoCo viewer
        ├── 远程模式：mjviser/Viser 以 30 Hz 更新 Web 场景
        ├── 每个仿真步：update_tau() → mj_step()
        └── 每 control_decimation 步：
            手柄 → update_cmd() → update_obs()
                 → update_model_in() → update_action()
```

类的职责如下：

- `MujocoDeploy`：接收 `MujocoSimConfig` 配置对象，统一管理可选 PlotJuggler 发送器，并负责合并 XML、创建 MuJoCo model/data、处理手柄、相机、重置、弹丸和实时仿真循环。
- `MujocoDeployWl`：使用 ONNX Runtime 的 CPU provider 推理，支持普通策略和带 `h_in/c_in` 的 RNN 策略，并把 16 维动作拆分为 12 个腿关节位置目标和 4 个轮关节速度目标。
- `Zb02wGyrateDeploy`：在 50 维 policy 观测后拼接 mode one-hot，并单独维护 GRU 的 `h_in/h_out`；不使用通用基类面向 LSTM 的 `h_in/c_in` 路径。
- `Zb02wUprightDeploy`：复用多模式切换和扭矩响应，在 53 维 policy 观测后拼接 mode one-hot，并维护 routing encoder 与 latent estimator 的两组 GRU hidden state。
- `MujocoDeployWh`：轻量扩展点；WH044X 的底盘模式切换和运动学控制实现在 `scripts/wh044x.py`。

## ZG 无状态多模式 MixActor

```bash
uv run --no-sync python mujoco_sim/run_script.py --filename=zg_gyrate
```

如果环境尚未安装 pygame，可使用 `uv run --no-sync --with pygame python mujoco_sim/run_script.py --filename=zg_gyrate`。

`zg_gyrate` 使用 `ZgGyrateConfig`，默认读取
`logs/rsl_rl/gyrate_mix/1_exported/policy.onnx` 和工作区内
`wl_locox/wl_loco/assets/robots/zg/mjcf/mjcf/zb02w.xml`。
场景在临时目录合并，加载后清理，不在机器人资产目录生成文件。

ONNX 输入只有 `obs: float32[1, 53]`，输出只有 `actions: float32[1, 16]`，不维护 RNN 状态。
观测依次为机体角速度（3）、重力投影（3）、相对腿关节角（12）、腿和轮关节速度（16）、
上一动作（16），最后追加三维 mode one-hot。X/Y/B 分别选择 mode 0/1/2，持续保持；L2 重置到 mode 0。

默认关节角与当前 ZG 训练资产一致，包括 hip 的 `(-0.05, 0.05, -0.05, 0.05)`。
观测按训练顺序裁剪、缩放；原始动作先限制为 ±100，再按腿位置 ×0.5、轮速 ×20 处理。
位置和轮速目标限制为 ±100，轮速额外应用 `0.01 rad/s` 连续死区。
复用旧 gyrate 的 PD 和 5 ms 达到 95% 的力矩响应；不调整 MJCF 力矩上限或复现训练的随机执行器延迟。
控制周期为 `0.0005 × 40 = 0.02 s`。重置到高度 0.62、默认腿部关节角和零速度。

## ZB02W 多模式 GRU MoE 策略

`zb02w_gyrate` 默认加载 `logs/rsl_rl/gyrate/1_exported/policy.onnx`。当前导出模型采用固定 batch size 1，ONNX 接口如下：

| 类型 | 名称 | 形状 | 说明 |
|---|---|---|---|
| 输入 | `obs` | `(1, 53)` | 50 维 policy 观测后拼接 3 维 mode one-hot |
| 输入 | `h_in` | `(1, 1, 256)` | 单层 GRU encoder 的 hidden state |
| 输出 | `actions` | `(1, 16)` | 12 个腿关节动作和 4 个轮子动作 |
| 输出 | `h_out` | `(1, 1, 256)` | 下一控制步使用的 GRU hidden state |

mode one-hot 的顺序与训练端一致：

| mode | 按键 | one-hot | 含义 |
|---|---|---|---|
| 0 | X | `[1, 0, 0]` | still |
| 1 | Y | `[0, 1, 0]` | gyrate |
| 2 | B | `[0, 0, 1]` | upright |

启动和仿真重置后 mode 均为 0。按键使用上升沿切换，松开后会保持当前 mode，直到按下另一个模式键；切换 mode 不会清空 GRU hidden state。仿真重置会同时把 mode 恢复为 0，并把 hidden state 清零。

### Upright 双 GRU ONNX 接口

`zb02w_upright` 默认加载 `logs/rsl_rl/su_flat_student/1_exported/policy.onnx`。53 维 policy 观测由角速度、重力投影、腿关节位置、全部关节速度、上一动作和速度指令组成，再拼接 3 维 mode one-hot。导出模型采用固定 batch size 1：

| 类型 | 名称 | 形状 | 说明 |
|---|---|---|---|
| 输入 | `obs` | `(1, 56)` | 53 维 policy 观测后拼接 3 维 mode one-hot |
| 输入 | `routing_h_in` | `(1, 1, 256)` | routing encoder GRU hidden state |
| 输入 | `estimator_h_in` | `(1, 1, 256)` | latent estimator GRU hidden state |
| 输出 | `actions` | `(1, 16)` | 12 个腿关节动作和 4 个轮子动作 |
| 输出 | `routing_h_out` | `(1, 1, 256)` | 下一控制步使用的 routing encoder hidden state |
| 输出 | `estimator_h_out` | `(1, 1, 256)` | 下一控制步使用的 latent estimator hidden state |

模式切换规则与 `zb02w_gyrate` 相同。切换时两组状态均由策略连续更新；仿真重置时全部清零。

### Upright TS 复杂地形 LSTM 策略

`zb02w_upright_ts` 继承 `Zb02wUprightDeploy`，运行训练端 `teacher_moe.py` 中
`StudentMoEActor` 导出的策略。默认模型为
`logs/rsl_rl/su_terrain_mix/1_exported/policy.onnx`，默认加载
`assets/terrains/rough_stairs.xml` 中的多组台阶、斜坡和高平台；机器人从原点平地开始。

```bash
conda run -n abt_wl python mujoco_sim/run_script.py --filename zb02w_upright_ts
```

| 类型 | 名称 | 形状 | 说明 |
|---|---|---|---|
| 输入 | `obs` | `(1, 98)` | `[policy 45, foot_height 6, privileged 45, mode 2]` |
| 输入 | `h_in` / `c_in` | `(3, 1, 256)` | student LSTM 的 hidden / cell state |
| 输出 | `actions` | `(1, 8)` | 6 个腿位置动作和 2 个后轮速度动作 |
| 输出 | `h_out` / `c_out` | `(3, 1, 256)` | 下一控制步的 LSTM 状态 |

45 维本体观测顺序为角速度3维、重力投影3维、腿关节相对位置12维、关节速度16维、
上一动作8维和速度指令3维。导出图只读取 `obs[:, :45]` 和 `obs[:, 96:]`，
中间51维保持零，无需地形扫描或 privileged 状态估计。

X 选择 mode0 `[1, 0]`，Y 选择 student mode1 `[0, 1]`，B 不切换模式。
启动和重置后均为 mode0；切换时 LSTM 状态持续更新，重置时 `h/c`、动作和扭矩响应缓存清零。
控制周期为10 ms（仿真步长0.5 ms、decimation 20），保留 upright 的手柄、扭矩响应和可视化。

前6个策略动作依次控制 `FL/FR/RL/RR thigh` 和 `RL/RR calf`，乘以0.5并加默认角度；
4个hip和2个前calf保持默认角度。后2个动作控制后轮，乘以20后应用0.01速度死区，
前轮速度目标为零。目标计算前动作裁剪到 `[-100, 100]`，观测仍保留原始8维动作。
物理控制使用完整12维腿位置目标、4维轮速目标及16维执行器扭矩。
固定腿关节的刚度为300，其余腿关节160，腿部阻尼3，轮速阻尼0.5。

路径可通过 `Zb02wUprightTsConfig(policy_path=..., terrain_xml_path=...)` 覆盖。
此入口要求上述 student ONNX 接口，文件缺失或接口不匹配会直接报错。

## PlotJuggler 遥测

轮足配置默认设置 `plotjuggler_enabled=True`，使用单个 `PlotJugglerUDP("127.0.0.1", 5005)` 发送 `actions`、`wheel_vel`、`cmd`、`obs`、`targ_pos`、`targ_vel` 和 `tau`。WH044X 与通用配置默认关闭。

不需要遥测或未安装 `data_vis` 时，可显式关闭：

```python
config = M20FlatConfig(plotjuggler_enabled=False)
```

关闭状态不会导入 `data_vis`。如果启用后导入、创建发送器或发送数据失败，`MujocoDeploy` 会发出一次 warning，将运行时开关以及 `self.config.plotjuggler_enabled` 更新为 `False`，随后停止发送但保持控制和仿真运行。

## ZB02W 深度相机

`zb02w_depth` 继承 `zb02w_ts` 的本体观测、student ONNX 推理和停车 PID，同时使用 MuJoCo 固定相机采集深度。student ONNX 每个控制步接收 `policy_obs (1, 53)`、最近一次采集的 `depth_image (1, 1, 36, 64)` 以及 `h_in/c_in (3, 1, 256)`，并把输出的 `h_out/c_out` 作为下一步循环状态。

默认相机固定在 `base_link`，相对位置为 `(0.375, 0.0175, 0.10225) m`，以 60 Hz 输出 64×36 深度图；垂直 FOV 为 47.83°，有效范围为 0.05–3.0 m，绝对近裁剪距离为 0.05 m。`depth_camera_quat` 使用训练端的 `wxyz` 姿态约定，其中 `+X` 为前向、`+Z` 为上方；模型初始化时会自动复合固定轴对齐，将 MuJoCo/OpenGL 相机的本地 `-Z` 观察轴对齐到训练端 `+X`。因此配置中的纯 `+Y` pitch 45° 最终会让相机朝机器人前方并向下 45°。

运行时提供两个数组：

- `depth_image_metric`：形状 `(36, 64)`，单位为米并裁剪到 `[0.3, 3.0]`；
- `depth_image`：形状 `(1, 1, 36, 64)`，近处为 1、远处为 0，直接输入 student ONNX 的深度编码器。
- `depth_points_world`：形状 `(N, 3)`，将有效深度按 `depth_pointcloud_stride` 下采样并反投影到 MuJoCo 世界坐标系，单位为米。

Matplotlib 窗口使用 `turbo` 伪彩色显示近远变化，默认以 10 Hz 刷新，并通过最近邻插值将 64×36 预览放大 4 倍至 256×144；颜色映射仍使用完整的 `depth_min`–`depth_max` 范围，不改变深度数据。二维预览的刷新周期独立于默认 60 Hz 的深度采集。MuJoCo 3D viewer 默认同时用红色球体显示深度点云。点云采用相机 `+X` 向右、`+Y` 向上、`-Z` 向前的坐标约定，并通过 `points_camera @ R_world_camera.T + camera_position` 转换到世界坐标。无命中或达到 `depth_max` 的像素不会生成点。

可以分别通过 `depth_camera_display=False` 和 `depth_pointcloud_display=False` 关闭二维窗口或三维点云。若 Matplotlib 交互式 GUI 后端不可用，二维窗口会告警并自动关闭，三维点云与深度采集不受影响。深度入口始终需要可用的 MuJoCo OpenGL 渲染后端；仅关闭预览窗口时可使用 EGL 等离屏后端。相机通过 `MjSpec` 动态加入编译模型，不会修改原始 ZB02W MJCF。

## 轮子静止 PID

RL 策略在停车时仍可能输出很小的非零轮速，单靠轮速度 PD 难以使轮子绝对静止。`MujocoDeployWl` 因此提供可选的停车 PID：保留策略原始轮速目标，并在接近静止时为每个轮子叠加一个以实际轮速为反馈的修正量。该修正是**目标轮速修正**，不是直接施加到 actuator 的力矩；修正后的目标仍由原有轮速度 PD 转换为力矩。

PID 仅在以下条件同时满足时激活：

1. `wheel_stop_pid_enabled` 为 `true`；
2. 三维速度指令满足 `norm(cmd) < 1e-3`；
3. 轮组实际转速满足 `abs(mean(wheel_velocity)) < 2.0`。

对每个轮子，目标静止速度为 0，因此误差为 `error = -wheel_velocity`。控制器使用 `ctrl_dt = simulation_dt * control_decimation` 计算积分项和微分项，并按以下方式修正策略目标：

```text
pid_output = clip(kp * error + ki * integral(error) + kd * derivative(error),
                  -output_limit, output_limit)
target_wheel_velocity = policy_target_wheel_velocity + pid_output
```

PID 输出带有限幅和抗积分饱和：当输出已经饱和且当前误差会让其进一步饱和时，暂停积分累积。首次激活时会把历史误差初始化为当前误差，避免微分项产生突变；PID 退出或仿真重置时，会清空积分、历史误差和激活状态。速度指令非零或轮组速度尚高时，轮速目标完全由策略输出决定。

当前 `Zb02wTsConfig` 已启用该功能，参数为：

```python
@dataclass(frozen=True, kw_only=True)
class Zb02wTsConfig(Zb02wRoughConfig):
    wheel_stop_pid_enabled: bool = True
    wheel_stop_pid_kp: float = 1.0
    wheel_stop_pid_ki: float = 2.0
    wheel_stop_pid_kd: float = 0.00005
    wheel_stop_pid_output_limit: float = 20.0
```

`XgTsGaitConfig` 默认关闭停车 PID，保留可配置的 PID 参数，其余现有 M20 / ZB02W 配置默认关闭停车 PID。调参时建议先限制 `wheel_stop_pid_output_limit`，再依次调整 `kp`、`ki` 和 `kd`，并观察停车阶段的各轮速度及目标轮速，避免振荡或积分累积过快。当前代码中的 `wheel_action_vel_deadzone` 仅被读取，相关死区处理已注释，因此该字段不会使策略轮速自动归零。

## 配置要点

配置位于 `mujoco_sim.configs`，均为冻结的关键字参数 dataclass。公共层级如下：

```text
MujocoSimConfig
├── WheelLeggedConfig
│   ├── M20FlatConfig
│   │   └── M20RoughConfig
│   ├── Zb02wFlatConfig
│   │   ├── Zb02wGyrateConfig
│   │   │   └── Zb02wUprightConfig
│   │   └── Zb02wRoughConfig
│   │       └── Zb02wTsConfig
│   │           └── Zb02wDepthConfig
│   └── XgTsGaitConfig
│       ├── XgFlatConfig
│       └── XgFallRecConfig
└── Wh044xConfig
```

M20 / ZB02W 的 Rough 和 TS 配置继承对应机器人的 Flat 配置；XG 以 TS gait 配置为基础派生 Flat 和跌倒恢复配置。所有序列参数使用 tuple；需要调整配置时应继续创建子类，而不是修改已有配置实例。

| 字段 | 作用 |
|---|---|
| `simulation_dt` | MuJoCo 仿真步长 |
| `control_decimation` | 每多少个仿真步更新一次策略 / 控制指令 |
| `policy_path` | M20 / ZB02W / XG 的 ONNX 策略路径 |
| `xml_path` | 机器人 MJCF 路径 |
| `terrain_xml_path` | 可选地形 MJCF；rough 配置使用 |
| `plotjuggler_enabled` | 是否启用可选 PlotJuggler UDP 遥测；轮足配置默认开启，其他配置默认关闭 |
| `depth_camera_link`, `depth_camera_pos`, `depth_camera_quat` | 深度相机挂载 link、位置及训练端 `+X` 前向坐标约定下的 `wxyz` 姿态；初始化时自动转换到 MuJoCo 相机轴 |
| `depth_camera_width`, `depth_camera_height`, `depth_camera_fovy` | 深度图分辨率及垂直视场角 |
| `depth_camera_near` | 深度相机绝对近裁剪距离；初始化时按 `model.stat.extent` 换算为 MuJoCo `znear` |
| `depth_camera_update_period`, `depth_min`, `depth_max` | 深度更新周期和有效距离范围 |
| `depth_camera_display` | 是否用 Matplotlib 实时显示 `turbo` 伪彩色深度图 |
| `depth_camera_display_update_period` | Matplotlib 预览刷新周期；默认为 `0.1 s`（10 Hz） |
| `depth_camera_display_scale` | Matplotlib 预览的最近邻整数放大倍数；默认为 `4` |
| `depth_pointcloud_display` | 是否在 MuJoCo 3D viewer 中显示深度点云 |
| `depth_pointcloud_stride`, `depth_pointcloud_radius` | 点云像素采样间隔和球形点半径；默认分别为 `1` 和 `0.01 m` |
| `num_obs`, `num_obs_hist`, `num_actions` | 策略观测、历史和动作维度 |
| `leg_joint_idx`, `wheel_joint_idx` | MuJoCo state 中的腿 / 轮关节索引 |
| `leg_actions_to_mujoco`, `wheel_actions_to_mujoco` | 策略动作到 MuJoCo actuator 的映射 |
| `kpsPos`, `kdsPos`, `kpsVel`, `kdsVel` | 腿位置 PD 与轮速度 PD 增益 |
| `action_scale_pos`, `action_scale_vel` | 策略动作到目标位置 / 速度的缩放 |
| `cmd_range`, `cmd_deadzone` | 手柄速度范围与死区 |
| `max_command_rate` | M20 / ZB02W / XG 指令变化率上限 |
| `remote_enabled` | 是否同时启用 TCP 虚拟手柄和 mjviser Web viewer；默认关闭 |
| `remote_host` | 两个远程服务的监听地址；默认 `127.0.0.1` |
| `remote_gamepad_port`, `remote_viewer_port` | 虚拟手柄与 Web viewer 端口；默认分别为 `5555`、`8080` |
| `remote_viewer_update_hz` | mjviser 场景更新频率；默认 `30 Hz` |
| `wheel_stop_pid_enabled` | 是否启用接近静止时的轮速 PID 修正；未配置时为 `false` |
| `wheel_stop_pid_kp`, `wheel_stop_pid_ki`, `wheel_stop_pid_kd` | 轮子静止 PID 的比例、积分和微分增益；未配置时为 `0.0` |
| `wheel_stop_pid_output_limit` | 单个轮子的 PID 目标轮速修正绝对值上限，必须大于 0；未配置时为 `5.0` |
| `is_rnn` | 是否由通用 `MujocoDeployWl` 按 `h_in/c_in` RNN 接口维护隐藏状态；`zb02w_gyrate` 和 `zb02w_upright` 的 GRU 由入口脚本管理，因此配置为 `false` |

部署时，观测的顺序、缩放、关节排列和动作缩放必须与训练端完全一致；修改这些字段前应同时核对训练配置和导出的 ONNX 输入 / 输出。

## 项目结构

```text
mujoco_sim/
├── run_script.py              # 统一入口，根据 --filename 执行 scripts/ 下的脚本
├── remote_client.py           # 本地手柄发送与 mjviser 浏览器入口
├── configs/                   # dataclass 配置：公共基类及各机器人 Flat/Rough/TS 子类
├── scripts/
│   ├── base/
│   │   ├── base.py            # 通用仿真循环
│   │   ├── base_wl.py         # 轮足 ONNX 推理与 PD 控制
│   │   └── base_wh.py         # WH 类机器人扩展点
│   ├── m20_flat.py
│   ├── m20_rough.py
│   ├── zb02w_flat.py
│   ├── zb02w_rough.py
│   ├── zb02w_gyrate.py
│   ├── zb02w_upright.py
│   ├── zb02w_ts.py
│   ├── zb02w_depth.py
│   ├── xg_ts_gait.py
│   └── wh044x.py
├── robots/
│   ├── M20_mjcf/              # M20 模型与 mesh
│   ├── ball/                  # 抗冲击测试弹丸
│   └── terrains/              # rough 台阶地形
├── utils/
│   ├── deploy_func.py         # 四元数和 PD 工具
│   ├── gait_generator.py      # 步态相位生成器
│   ├── gamepad_pygame.py      # pygame 手柄封装与诊断入口
│   ├── remote_gamepad.py      # SSH/TCP 手柄发送端与虚拟手柄
│   └── projectile.py          # 弹丸管理器
├── tools/
│   ├── rsync_web.py           # 模型拉取与文件同步启动入口
│   ├── urdf2xml_web.py        # URDF 转换启动入口
│   ├── pt_model_web.py        # PT 子网络替换启动入口
│   ├── core/                 # 模型拉取、rsync、URDF 转换功能模块
│   ├── web/                  # Web 服务、任务管理与 HTTP 接口
│   └── templates/            # HTML 页面
└── test/                      # 调试脚本与 notebook（部分依赖旧工程路径）
```

## 添加新机器人或场景

1. 在 `configs/` 中继承对应机器人的 Flat 配置类，只覆盖新场景需要修改或新增的字段。
2. 在 `scripts/` 新建同名入口脚本，实例化该配置类并传给 `MujocoDeploy`、`MujocoDeployWl` 或 `MujocoDeployWh` 子类。
3. 按控制方式实现 `update_obs()`、`update_model_in()`、`update_action()`、`update_tau()`；需要初始化或重置内部状态时覆盖 `_init_control()` / `_reset_control()`。
4. 核对 observation、action、关节和 actuator 的维度及顺序。
5. 使用 `python mujoco_sim/run_script.py --filename=<name>` 启动。

如果只是为现有机器人新增地形，可以在配置中增加 `terrain_xml_path` 并复用对应入口逻辑。

## 工具目录

`tools/` 顶层仅保留三个启动入口（以及包标记 `__init__.py`）。HTML 页面位于 `tools/templates/`，
Web 服务实现位于 `tools/web/`，文件传输、URDF 转换和 PT 模型处理模块位于 `tools/core/`。
页面和配置位置根据模块路径确定，不依赖启动时的当前目录。

## URDF 转 MJCF

使用独立的本机 Web 服务配置和执行转换：

```bash
uv run python mujoco_sim/tools/urdf2xml_web.py
```

浏览器打开 **http://127.0.0.1:8767**。服务仅监听本机，可持续运行，按 `Ctrl+C` 退出。
如需修改端口，启动时添加 `--port 8768`。模型拉取 Web 独立运行，两者互不影响。

1. 填写或浏览选择运行服务的机器上的 URDF 文件，并填写浮动基座名称（例如 `base_link`）。
2. 输出 XML 留空时自动使用 URDF 同目录、同名的 `.xml`，也可填写路径或选择输出目录。
3. 根据需要勾选“覆盖已有 XML”，在“高级设置”中调整转换参数，然后点击“开始转换”。
4. 查看实际转换阶段、实时日志和最终输出路径；失败时页面显示具体错误。

目录浏览只列出当前目录的一层内容，支持返回上级和直接输入目录。输入文件选择显示目录及 `.urdf` 文件，
输出目录、package 搜索目录和映射目录使用目录选择。文件均保留在服务所在机器，不需要上传。

| 页面设置 | 默认值 / 行为 |
|---|---|
| 输入 URDF、基座名称 | 留空，必填；基座名称须符合现有浮动基座转换要求 |
| 输出 XML | 输入 URDF 同目录、同名 `.xml` |
| 覆盖已有 XML | 关闭；已存在时明确报错 |
| 修复 mesh 路径 | 开启；查找相邻 meshes 目录并解析 package 路径 |
| 保留视觉模型 | 开启 |
| 自动添加 motor | 开启，仅处理标量可动关节 |
| motor 力矩上限 | `99`，生成 `[-99, 99]` 的 ctrlrange/forcerange |
| Package 搜索目录 | 空列表，可新增、删除、浏览目录 |
| Package 路径映射 | 空列表，可新增、删除包名和目录的映射，优先于自动搜索 |
| 保留中间 URDF | 关闭；开启后输出 `<XML名称>_resolved_mesh_paths.urdf` |
| 允许缺失 mesh | 关闭；开启仅表示继续交给 MuJoCo 编译，不保证转换成功 |

表单不保存到文件或浏览器存储，每次打开页面恢复默认值。刷新页面可查看当前或最近一次任务的状态与日志，
服务重启后清空任务状态。同时只允许一个转换任务，日志最多保留最近 2000 行并提示省略行数。

转换在按需创建的子进程中执行。原始 URDF 不改写，输出先生成到目标目录内的临时 XML，经过全部后处理和
质量校验后再发布；覆盖时原子替换，否则拒绝覆盖转换期间新出现的同名文件。转换失败时保留已有 XML。
正常退出服务会终止转换子进程并清理临时产物。空闲时不启动 MuJoCo 子进程、不扫描目录、不轮询任务。

`tools/core/urdf2xml.py` 仅保留 Python 转换函数，不再提供命令行转换操作。转换继续使用 MuJoCo 官方 API，
处理浮动基座、视觉/碰撞分类、灯光、地面、motor 和最终质量校验；最终 XML 的 mesh 路径相对于输出目录，
保留的中间 URDF 中 mesh 使用绝对路径。Web 展示阶段和日志，不包含三维预览。

## 模型拉取与文件同步

从工作区根目录启动统一 Web 服务：

```bash
uv run python mujoco_sim/tools/rync_web.py
```

浏览器打开 **http://127.0.0.1:8766**。服务仅监听本机，可持续运行，按 `Ctrl+C` 退出。
页面通过“最新模型拉取”和“文件同步”两个同级选项切换功能；SSH 主机及端口共用，路径分别管理。
原 `rsync_sync.sh`、`rsync_l40.sh` 已移除，同步统一在网页操作。

### 最新模型拉取

- 新增、编辑或删除 SSH 主机，为每台主机管理多组模型远端目录、本地目录和文件匹配规则。
- 选择一组路径，点击“拉取最新文件”：按修改时间选择最新一级子目录，再选择最新匹配文件，时间相同时按名称排序。
- 默认跳过同名文件；勾选“覆盖已有文件”后先下载临时文件，成功后原子替换。失败保留原文件。
- 本地目标目录需要事先存在，文件匹配规则默认为 `model_*.pt`。

### 文件同步（本地 → 远端）

选择 SSH 主机，以复选框选择本次同步的路径，点击“开始同步”。打开页面或切换主机时默认全部勾选，
可逐项取消或使用全选/取消全选。路径名称、本地源路径、远端目标路径均可新增、编辑和删除。
本地源支持文件或目录，目录同步复制目录内容；所有路径均为绝对路径。

已从原脚本导入以下 6 组配置：

| SSH 主机 | 本地路径（相对工作区） | 远端根目录下的同名路径 |
|---|---|---|
| `zb5090` | `proj/velocity_xg`、`wl_locox` | `/home/chensj/proj/isaac_ws/` |
| `l40` | `proj/abt_zg`、`proj/velocity_zg`、`proj/velocity_xg`、`wl_locox` | `/data/chensj/isaac_ws/` |

同步覆盖远端同名文件，保留远端额外文件，不启用删除。远端目标父目录需要事先存在。
勾选“仅预览变更”执行 rsync dry-run，仍会连接远端，但不改写远端文件。
任务按配置顺序串行执行勾选项；一项失败即停止，页面保留已完成项，并将后续项标为未执行。

“共用忽略规则”每行一条 rsync exclude 规则，忽略空行。保存后对所有主机、所有同步路径生效，
不参与模型拉取的文件匹配；有未保存修改时需先保存才能开始同步。初始规则为：

```text
.git
build/
.vscode/
__pycache__/
*.egg-info/
```

页面显示已完成路径数、当前路径、该路径的 rsync 字节/百分比进度和实时日志，不估算跨路径总字节百分比。
日志最多保留最近 2000 行并提示省略行数。SSH、rsync 或远端路径错误会直接显示。

### 配置与运行

配置继续保存在 `mujoco_sim/configs/pull_file_web.json`。`hosts[].paths` 保存已有模型路径，
`hosts[].sync_paths` 保存同步路径，根节点 `exclude_patterns` 保存共用忽略规则。页面增删改原子保存到 JSON。
旧自定义 JSON 缺少新字段时，初始化为空同步路径和上述忽略规则，保存时写入新字段；已有值不会被覆盖。
文件损坏时明确报错，不会自动重置。指定的新配置文件不存在时，从仓库 JSON 复制初始化。

```bash
uv run python mujoco_sim/tools/rync_web.py --port 8768 --config /tmp/my_sync.json
```

连接使用系统 OpenSSH 配置别名或 `user@host`、密钥及 SSH agent，端口留空时使用系统配置。
请先在终端完成目标主机首次信任及认证，确认 `ssh -o BatchMode=yes l40 true` 可以运行。
模型拉取的远端需支持 SFTP 并安装 `python3`；文件同步的本地和远端都需安装 `rsync`。
不在网页输入或保存密码，不关闭主机密钥验证，不提供任意 rsync 参数输入。

同时只运行一个拉取或同步任务。任务使用提交时的配置快照，运行中修改配置仅影响后续任务。
刷新页面可恢复当前任务状态；服务重启后保留配置，任务状态不持久化，也不自动重试。
空闲时不连接远端、不扫描文件、不轮询任务；任务完成后关闭进度订阅，正常退出服务时终止 SSH/SFTP/rsync 子进程。

## PT 模型子网络替换

```bash
uv run python mujoco_sim/tools/pt_model_web.py
```

访问 **http://127.0.0.1:8768**，可使用 `--port 8769` 修改端口。服务仅监听本机。
入口位于 `tools/pt_model_web.py`，功能模块为 `tools/core/pt_model.py`，Web 服务位于
`tools/web/pt_model_app.py`，HTML 位于 `tools/templates/pt_model_web.html`。

1. 填写或浏览选择本机主 `.pt` checkpoint，点击“加载主模型”。
2. 加载一个或多个来源模型。网络卡片显示 Actor 子网络、隐藏层尺寸、完整输入/输出维度及张量详情。
3. 新增替换映射，逐条选择“主模型目标子网络 ← 来源模型子网络”，点击“检查全部映射”。
4. 检查通过后，确认映射和优化器处理说明，填写输出路径或选择目录，点击“导出新模型”。

首版支持包含 `actor_state_dict` 的 RSL-RL 权重型 checkpoint，使用 CPU 和
`torch.load(..., weights_only=True)` 读取，不导入 checkpoint 指定的模型类，不回退到不受限反序列化。
TorchScript、序列化完整 Module 及其他 checkpoint 格式会明确报错。网络结构根据数字层编号的 Linear
权重推断，不能推断激活函数、观测/动作语义或分支路由；未识别结构作为只读张量展示。

例如 `gyrate_mix/2026-12-23_16-00-57/model_10000.pt` 的两个 Actor 分支为：

| 子网络 | 简化显示 | 完整维度 |
|---|---|---|
| `mlp.mlp1` | MLP 512×256×128 | 52→512→256→128→16 |
| `mlp.mlp2` | MLP 512×256×128 | 50→512→256→128→16 |

可从 `gyrate_upright/2026-12-23_17-42-10/model_105000.pt` 选择兼容分支替换。
这两个模型的同名分支兼容；`mlp1` 和 `mlp2` 的输入维度不同，不能直接互换。
兼容检查要求去除前缀后的完整张量键集合、形状和 dtype 一致，包括选中前缀内的 buffers，
不裁剪、不补齐、不转换 dtype，不允许重复或重叠目标。结构兼容不代表观测、动作及激活函数语义相同。

仅替换选中的 Actor 子网络。Critic、未选中的 Actor 参数、分布参数和归一化状态（若在选中前缀之外）
以及主 checkpoint 的其他字段保持原值。导出时将主 `optimizer_state_dict.state` 清空，保留
`param_groups` 和超参数；`iter`、`infos` 及其他独立优化器状态保持主模型值。新权重的首次训练更新会
重新建立优化器动量。每次导出均从主模型加载时的原始快照创建副本，不累积前一次导出的修改。

输出默认为主模型同目录的 `<名称>_reloaded.pt`，默认不覆盖已有输出。禁止覆盖任何已加载的输入文件。
先写临时文件、重新读取并核对结果，再发布；覆盖时原子替换，未允许覆盖时防止同名文件竞争。
输入模型文件不改写。加载后的模型是内存快照，磁盘文件后续变化不会自动重载；需要时手动重新加载。

任务状态通过 SSE 显示，刷新页面可查看已加载模型和最近任务；替换映射及表单不持久化。
同时只允许一个加载或导出任务，空闲时不扫描目录、不轮询、不占用 GPU。
可移除来源模型或清空全部已加载模型以释放内存；服务重启后不保留缓存与任务。
