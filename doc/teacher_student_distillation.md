# Sim-to-Real 教师-学生双网络策略蒸馏（lingsi_d30w 四轮足盲走全地形）

## 1. 背景与动机

物理机器人上有一类状态在仿真里能拿到、在真机上却**测不到或测不准**：

| 状态 | 仿真可得 | 真机问题 |
| --- | --- | --- |
| `base_lin_vel`（机体系线速度） | ✓ | 无外部动捕/里程计漂移，绝对速度不可靠 |
| `height_scanner`（高程射线扫描） | ✓ | 需要额外雷达/相机，成本高、易坏 |
| `joint_effort`（关节力矩） | ✓ | 可测，但作为观测会放大模型-真实动力学 gap |

如果直接用只含本体感知（proprioception）的观测训练 PPO，盲走全地形（楼梯 / 坡道 / 碎石 / 箱子）的探索效率很低、策略易陷入局部最优。**教师-学生蒸馏（teacher-student distillation）** 用一条「特权网络」把困难地形先学会，再把行为蒸馏给一个「盲走网络」，让部署模型在真机上**不依赖任何特权信息**也能走出同样/接近的步态。

## 2. 总体框架

```
┌────────────────────────────────────────────────────────────────────────────┐
│                            阶段一：教师 PPO（特权）                          │
│                                                                            │
│   obs(critic, 特权) ──► Actor [512,256,128] ──► 动作(12 腿关节 + 4 轮)      │
│        │                                        │                          │
│        └─ base_lin_vel + height_scanner          ▼                          │
│           + joint_effort                    Critic  V(s)                    │
│                                                                            │
│   输出：特权教师 actor（冻结）  model_*.pt                                    │
└────────────────────────────────────────────────────────────────────────────┘
                                      │ 行为克隆 (MSE loss)
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                          阶段二：学生蒸馏（盲走）                            │
│                                                                            │
│   obs(policy, 盲走) ──► Student [512,256,128] ──► 动作  ──┬─ MSE ──► 教师动作 │
│        │                                                  │                │
│        └─ ang_vel / projected_gravity / cmd /            │                │
│           joint_pos / joint_vel / last_action (5 步历史)  └─► 部署到真机      │
│                                                                            │
│   特权观测(critic) 只喂给教师，学生永远看不到 base_lin_vel / height_scanner。    │
└────────────────────────────────────────────────────────────────────────────┘
```

核心思想：**同一个环境**同时计算两组观测，由 runner 的 `obs_groups` 决定「谁看哪组」：

| 观测组 | 内容 | 用途 |
| --- | --- | --- |
| `policy` | 本体感知（盲走）：`base_ang_vel`、`projected_gravity`、`velocity_commands`、`joint_pos_rel`、`joint_vel_rel`、`last_action`，**5 步历史 + 噪声扰动** | 学生（部署）输入 |
| `critic` | 特权：在 `policy` 之上追加 `base_lin_vel`、`joint_effort`、`height_scanner`（高程射线扫描） | 教师（特权）输入 |

`obs_groups` 映射（定义在 [rsl_rl_distillation_cfg.py](../source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_distillation_cfg.py)）：

- 教师 PPO：`{"policy": ["critic"], "critic": ["critic"]}` —— actor 直接读特权 `critic` 组，训练出来的 actor 就是**特权教师**。
- 学生蒸馏：`{"policy": ["policy"], "teacher": ["critic"]}` —— 学生 actor 只读盲走 `policy` 组，教师网络读特权 `critic` 组。

## 3. 机器人：GeesunDog lingsi_d30w（D30W 四轮足）

- 资产：`GEESUN_DOG_CFG`（URDF 按需转 USD，见 `unitree.py::ensure_geesun_dog_usd`）。
- 基座 `base_link`，四条轮腿：12 个腿关节（hip/thigh/calf，**位置控制**）+ 4 个轮关节（**速度伺服**）。
- 轮子自由滚动（`WHEEL_ACTION_SCALE = 20.0`），是真正的「轮 + 足」混合平台，既能滚动也能抬腿越障。
- 轮子即「脚」：`FOOT_BODY_NAMES = ".*_wheel"`，奖励里的抬脚/滑动/离地间隙都以轮子为准。

## 4. 观测与动作

- **动作（16 维）**：12 个腿关节位置目标（`scale=0.35`）+ 4 个轮关节速度目标（`scale=20.0`）。
- **学生观测（`policy`）**：本体感知，`history_length=5`（用 5 步历史替代绝对速度的缺失），`enable_corruption=True`（训练时加噪声，提升 sim-to-real 鲁棒性）。
- **教师观测（`critic`）**：额外包含绝对线速度 + 高程扫描 + 关节力矩，无历史窗口（特权信息本身就够用）。

> `height_scan` 实现：`RayCasterCfg` 从 `base_link` 向下打 16×10 网格射线，`mdp.height_scan` 取 `offset=0.5` 后的相对高程，`clip=(-1,1)`。这正是真机上最难获得、因此必须蒸馏掉的信息。

## 5. 全地形与奖励

地形为**全地形混合**：楼梯上 25% / 楼梯下 20% / 平地 15% / 随机碎石 15% / 箱子 10% / 坡道 15%，配 `TerrainGeneratorCfg` 课程（难度 0→1）。

奖励（关键项）：
- 任务：`track_lin_vel_xy`(1.5)、`track_ang_vel_z`(0.75)、`body_climb_progress_peak`(2.0，仅对**新的最高高度**付费，抑制原地抖动骗分)。
- 姿态/能耗：`flat_orientation_l2`(-2.5)、`lin_vel_z_l2`(-2.0)、关节速度/加速度/力矩惩罚。
- 足部（轮子）：`feet_air_time`(2.0)、`feet_slide`(-0.5)、`foot_clearance_air`(1.0，**空中才计费**)、`air_time_variance_penalty`(-1.0)。
- 非期望接触：`undesired_contacts`(-1.0，hip/thigh/calf 触地)。

课程：`terrain_levels_vel_strict` + `adaptive_stairs_levels`（按**真实爬升**升档，而非水平位移）+ `gated_lin_vel_cmd_levels`（速度指令课程）。

## 6. 两阶段训练命令

先确认已激活环境并安装包（首次）：

```bash
conda activate env_isaaclab_sim51
./unitree_rl_lab.sh -i
```

### 阶段一：训练特权教师（PPO）

```bash
./unitree_rl_lab.sh -t --task Unitree-GeesunDog-LingsiD30W-Rough-Teacher \
    --num_envs 4096 --max_iterations 50000
```

训练完成后，教师 actor 保存在 `logs/rsl_rl/unitree_geesun_lingsi_d30w_teacher_student/<时间戳>_<run_name>/model_<iter>.pt`。

### 阶段二：蒸馏盲走学生

```bash
./unitree_rl_lab.sh -t --task Unitree-GeesunDog-LingsiD30W-Rough-Blind-Distill \
    --num_envs 4096 --max_iterations 50000 \
    --checkpoint logs/rsl_rl/unitree_geesun_lingsi_d30w_teacher_student/<时间戳>/model_<iter>.pt
```

`--checkpoint` 指向阶段一产出的教师模型（也可用 `--load_run` 正则匹配最新一次）。蒸馏 runner 会加载教师 actor 到 `StudentTeacher.teacher` 并冻结，仅用 MSE 更新学生。

### 推理 / Sim-to-Real 部署

```bash
./unitree_rl_lab.sh -p --task Unitree-GeesunDog-LingsiD30W-Rough-Blind-Distill \
    --checkpoint logs/rsl_rl/unitree_geesun_lingsi_d30w_teacher_student/<时间戳>/model_<iter>.pt
```

部署时只需学生网络（本体感知输入），特权观测 `critic` 组完全不需要。

## 7. 文件结构

```
tasks/locomotion/
├── agents/
│   └── rsl_rl_distillation_cfg.py          # 教师 PPO runner + 蒸馏 runner（obs_groups 在此）
├── mdp/                                    # 移植自旧仓库的奖励 / 课程 / 速度指令 / 观测
│   ├── rewards.py  curriculums.py  observations.py
│   └── commands/velocity_command.py
└── robots/geesun_dog/lingsi_d30w/
    ├── __init__.py                         # 注册 Rough-Teacher / Rough-Blind-Distill 两个任务
    └── velocity_env_cfg.py                 # 单一环境：两组观测 + 全地形 + 奖励/课程
assets/robots/
├── unitree.py                              # GEESUN_DOG_CFG + URDF→USD 转换
└── unitree_actuators.py                    # D30W / GeesunDog 执行器模型
```

## 8. 关键设计决策

1. **单一环境、两组观测**：教师和学生共用一份奖励/课程，仅 `obs_groups` 不同，避免两套环境漂移。
2. **共享实验名**：教师与蒸馏共用 `experiment_name`，蒸馏自动在同一 `logs/rsl_rl/<name>/` 下找到教师 checkpoint，并**续用教师的课程 sidecar**（地形/指令课程从教师结束处继续）。
3. **学生 5 步历史**：用历史窗口在观测层面补偿 `base_lin_vel` 缺失，让学生能「从 proprioception 推断速度」。
4. **`hidden_dims` 对齐**：教师 PPO actor 与蒸馏 `teacher_hidden_dims` 必须一致（`[512,256,128]`），否则教师 checkpoint 无法加载。

## 9. 回退说明

Go2 上的改动已回退：`unitree.py` / `go2/__init__.py` 恢复原状，删除了 `go2/rough_env_cfg.py` 与临时 `agents/rsl_rl_distillation_cfg.py`；`scripts/rsl_rl/train.py` 中的 `DistillationRunner` 通用支持保留（属于框架层，Go2 与 Geesun 共用）。
