# Unitree RL Lab（中文）

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)
[![Discord](https://img.shields.io/badge/-Discord-5865F2?style=flat\&logo=Discord\&logoColor=white)](https://discord.gg/ZwcVwxv5rq)

## 概述

本项目提供一套面向宇树（Unitree）机器人的强化学习环境，构建于 [IsaacLab](https://github.com/isaac-sim/IsaacLab) 之上。

目前支持 Unitree **Go2**、**H1** 与 **G1-29dof** 机器人。

<div align="center">

| <div align="center"> Isaac Lab 仿真 </div>                                                                                       | <div align="center"> Mujoco </div>                                                                                                | <div align="center"> 实物 </div>                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [<img src="https://oss-global-cdn.unitree.com/static/d879adac250648c587d3681e90658b49_480x397.gif" width="240px">](g1_sim.gif) | [<img src="https://oss-global-cdn.unitree.com/static/3c88e045ab124c3ab9c761a99cb5e71f_480x397.gif" width="240px">](g1_mujoco.gif) | [<img src="https://oss-global-cdn.unitree.com/static/6c17c6cf52ec4e26bbfab1fbf591adb2_480x270.gif" width="240px">](g1_real.gif) |

</div>

## 安装

- 按照[安装指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)安装 Isaac Lab。
- 安装 Unitree RL IsaacLab 独立环境。
  - 在 Isaac Lab 安装目录之外，单独克隆或复制本仓库：
    ```bash
    git clone https://github.com/unitreerobotics/unitree_rl_lab.git
    ```
  - 使用已安装 Isaac Lab 的 python 解释器，以可编辑模式安装本库：
    ```bash
    conda info --envs
    conda activate env_isaaclab_sim51
    ./unitree_rl_lab.sh -i
    # 重启 shell 以激活环境变量变更。
    ```
- 下载宇树机器人描述文件

  *方式一：使用 USD 文件*
  - 从 [unitree\_model](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/main) 下载宇树 USD 文件，并保持目录结构
    ```bash
    git clone https://huggingface.co/datasets/unitreerobotics/unitree_model
    ```
  - 在 `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py` 中配置 `UNITREE_MODEL_DIR`。
    ```bash
    UNITREE_MODEL_DIR = "</home/user/projects/unitree_usd>"
    ```
  *方式二：使用 URDF 文件【推荐】* 仅适用于 IsaacSim >= 5.0
  - 从 [unitree\_ros](https://github.com/unitreerobotics/unitree_ros) 下载宇树机器人 URDF 文件
    ```
    git clone https://github.com/unitreerobotics/unitree_ros.git
    ```
  - 在 `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py` 中配置 `UNITREE_ROS_DIR`。
    ```bash
    UNITREE_ROS_DIR = "</home/user/projects/unitree_ros/unitree_ros>"
    ```
  - 【可选】：若想使用 URDF 文件，请修改 *robot\_cfg.spawn*
- 通过以下方式验证环境是否安装正确：
  - 列出可用任务：
    ```bash
    ./unitree_rl_lab.sh -l # 比 isaaclab 更快的版本
    ```
  - 运行一个任务：
    g1：平地  2026-07-08\_14-09-16
    GO2：平地 unitree\_go2\_velocity/2026-07-08\_21-46-54
    ```bash
    ./unitree_rl_lab.sh -t --task Unitree-G1-29dof-Velocity # 支持任务名自动补全
    # 等价于
    conda run -n env_isaaclab_sim5  python scripts/rsl_rl/train.py --headless --task Unitree-G1-29dof-Velocity --num_envs 12000 --resume  --load_run 2026-07-21_13-42-56

    conda run -n env_isaaclab_sim5 python scripts/rsl_rl/train.py --headless --task Unitree-Go2-Velocity --num_envs 12000 --resume

    tensorboard --logdir logs/rsl_rl/

    ```
  - 使用训练好的策略进行推理：
    ```bash
    ./unitree_rl_lab.sh -p --task Unitree-G1-29dof-Velocity # 支持任务名自动补全
    # 等价于
    conda run -n env_isaaclab_sim5 python scripts/rsl_rl/play.py --task Unitree-G1-29dof-Velocity
    conda run -n env_isaaclab_sim5 python scripts/rsl_rl/play.py --task Unitree-Go2-Velocity 
    ```

## 部署

模型训练完成后，需要先在 Mujoco 中对训练好的策略进行 sim2sim，以测试模型性能，然后再进行 sim2real 部署。

### 环境准备

```bash
# 安装依赖
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev
# 安装 unitree_sdk2
git clone git@github.com:unitreerobotics/unitree_sdk2.git
cd unitree_sdk2
mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=OFF # 安装到 /usr/local 目录
sudo make install
# 编译 robot_controller
cd unitree_rl_lab/deploy/robots/g1_29dof # 或其他机器人
mkdir build && cd build
cmake .. && make
```

### Sim2Sim

安装 [unitree\_mujoco](https://github.com/unitreerobotics/unitree_mujoco?tab=readme-ov-file#installation)。

- 将 `/simulate/config.yaml` 中的 `robot` 设为 g1
- 将 `domain_id` 设为 0
- 将 `enable_elastic_hand` 设为 1
- 将 `use_joystck` 设为 1

```bash
# 启动仿真
cd unitree_mujoco/simulate/build
./unitree_mujoco
# ./unitree_mujoco -i 0 -n eth0 -r g1 -s scene_29dof.xml # 备选启动方式
```

```bash
cd unitree_rl_lab/deploy/robots/g1_29dof/build
./g1_ctrl
# 1. 按 [L2 + Up] 让机器人站立
# 2. 点击 mujoco 窗口，然后按 8 让机器人脚部接触地面
# 3. 按 [R1 + X] 运行策略
# 4. 点击 mujoco 窗口，然后按 9 取下弹性带
```

### Sim2Real

你可以直接使用该程序控制机器人，但请确保机器人板载控制程序已关闭。

```bash
./g1_ctrl --network eth0 # eth0 为网卡名称
```

## 致谢

本仓库的构建离不开以下开源项目的支持与贡献，特别感谢：

- [IsaacLab](https://github.com/isaac-sim/IsaacLab)：训练与运行代码的基础。
- [mujoco](https://github.com/google-deepmind/mujoco.git)：提供强大的仿真能力。
- [robot\_lab](https://github.com/fan-ziqi/robot_lab)：参考了项目结构与部分实现。
- [whole\_body\_tracking](https://github.com/HybridRobotics/whole_body_tracking)：通用的类人控制框架，用于运动跟踪。

***

## 附：GeesunDog lingsi\_d30w 四轮足 · 教师-学生策略蒸馏（Sim-to-Real）

> 基于 IsaacLab / rsl\_rl 的 **Sim-to-Real 教师-学生双网络策略蒸馏**：用包含 `height_scanner`（高程射线扫描）+ `base_lin_vel`（机体系线速度）等**特权信息**的网络做**教师**，引导仅使用**本体感知（proprioception）输入的**学生网络做行为克隆（MSE），使部署到真机的策略**不依赖绝对速度、高程扫描等敏感信息**即可实现盲走全地形运动控制。
>
> 目标机器人：GeesunDog **lingsi\_d30w**（D30W 四轮足），12 个腿关节位置控制 + 4 个轮关节速度伺服，轮子自由滚动，轮子即「脚」。完整文档见 [doc/teacher\_student\_distillation.md](doc/teacher_student_distillation.md)。

### 整体框图

```mermaid
flowchart TB
    subgraph ENV["单一环境：同时计算两组观测"]
        P["policy 观测<br/>盲走本体感知<br/>（5 步历史 + 噪声）"]
        C["critic 观测<br/>特权<br/>（线速度 + 高程扫描 + 关节力矩）"]
    end

    subgraph T["阶段一 · 教师 PPO（特权）"]
        C1["critic 观测"] --> TA["Teacher Actor<br/>[512,256,128] · elu"] --> A1["动作<br/>12 腿 + 4 轮"]
    end

    subgraph D["阶段二 · 学生蒸馏（盲走 · MSE）"]
        P1["policy 观测"] --> ST["Student<br/>[512,256,128] · elu"] --> A2["学生动作"]
        C2["critic 观测"] --> TT["Teacher（冻结）"] --> A3["教师动作"]
        A2 -. MSE .- A3
    end

    C --> C1
    C --> C2
    P --> P1
    TA -. "冻结教师权重" .-> TT
    ST --> DEPLOY["部署 · 盲走 Student → 真机"]
```

核心思想：**同一个环境**同时计算两组观测，由 runner 的 `obs_groups` 决定「谁看哪组」。

| 观测组      | 内容                                                                                                                          | 用途       |
| -------- | --------------------------------------------------------------------------------------------------------------------------- | -------- |
| `policy` | 本体感知：`base_ang_vel`、`projected_gravity`、`velocity_commands`、`joint_pos_rel`、`joint_vel_rel`、`last_action`（**5 步历史 + 噪声扰动**） | 学生（部署）输入 |
| `critic` | 特权：在 `policy` 之上追加 `base_lin_vel`、`joint_effort`、`height_scanner`                                                           | 教师（特权）输入 |

`obs_groups` 映射（见 `agents/rsl_rl_distillation_cfg.py`）：

- 教师 PPO：`{"policy": ["critic"], "critic": ["critic"]}` —— actor 直接读特权 `critic` 组，训练出**特权教师**。
- 学生蒸馏：`{"policy": ["policy"], "teacher": ["critic"]}` —— 学生 actor 只读盲走 `policy` 组，教师读特权 `critic` 组。

### 实现说明

完整可独立运行的教学级实现见 [`agents/student_teacher.py`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/student_teacher.py)；生产训练实际使用 rsl\_rl 库的等价类（`ActorCritic` / `StudentTeacher` / `Distillation`），通过 [`agents/rsl_rl_distillation_cfg.py`](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_distillation_cfg.py) 配置接入。二者逻辑一一对应。

**教师模型** **`TeacherActorCritic`**（特权 Actor-Critic，PPO 训练，输出的 actor 即特权教师）：

```python
class TeacherActorCritic(nn.Module):
    def __init__(self, num_priv_obs, num_actions,
                 hidden_dims=(512, 256, 128), activation="elu", init_noise_std=1.0):
        super().__init__()
        self.actor = _mlp(num_priv_obs, num_actions, hidden_dims, activation)  # 特权 -> 动作
        self.critic = _mlp(num_priv_obs, 1, hidden_dims, activation)           # 特权 -> V(s)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))      # 对角高斯噪声

    def act(self, priv_obs):            # PPO 采样（探索）
        mean = self.actor(priv_obs)
        return torch.distributions.Normal(mean, self.std.expand_as(mean)).sample()

    def act_inference(self, priv_obs):  # 确定性均值 -> 蒸馏监督目标
        return self.actor(priv_obs)

    def evaluate(self, priv_obs):       # 价值估计
        return self.critic(priv_obs)

    def actor_state_dict(self):         # 只导出 actor 权重供蒸馏加载
        return {k: v for k, v in self.state_dict().items() if k.startswith("actor.")}
```

**蒸馏模型** **`StudentTeacherDistill`**（盲走 Student 可训练 / 冻结 Teacher 提供监督）：

```python
class StudentTeacherDistill(nn.Module):
    def __init__(self, num_student_obs, num_teacher_obs, num_actions,
                 student_hidden_dims=(512, 256, 128), teacher_hidden_dims=(512, 256, 128),
                 activation="elu"):
        super().__init__()
        self.student = _mlp(num_student_obs, num_actions, student_hidden_dims, activation)
        self.teacher = _mlp(num_teacher_obs, num_actions, teacher_hidden_dims, activation)
        self.teacher.eval()                       # 冻结教师
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def load_teacher_from_ppo(self, ppo_state_dict):
        # 从教师 PPO checkpoint 提取 actor.* 键，重映射到 teacher（hidden_dims 必须一致）
        teacher_sd = {k.replace("actor.", ""): v
                      for k, v in ppo_state_dict.items() if k.startswith("actor.")}
        self.teacher.load_state_dict(teacher_sd, strict=True)
        self.teacher.eval()

    def student_forward(self, blind_obs):   # 盲走 -> 学生动作（训练）
        return self.student(blind_obs)

    @torch.no_grad()
    def teacher_forward(self, priv_obs):    # 特权 -> 教师动作（监督目标）
        return self.teacher(priv_obs)
```

**MSE 行为克隆** **`distill_train_step`**（仅对学生参数反向）：

```python
def distill_train_step(model, optimizer, blind_obs, priv_obs,
                       loss_fn=F.mse_loss, max_grad_norm=1.0):
    student_action = model.student_forward(blind_obs)
    teacher_action = model.teacher_forward(priv_obs)   # no_grad
    loss = loss_fn(student_action, teacher_action)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.student.parameters(), max_grad_norm)
    optimizer.step()
    return loss.item()
```

**观测维度**

| 对象          | 组成                                                                                 | 维度                   |
| ----------- | ---------------------------------------------------------------------------------- | -------------------- |
| 学生 `policy` | ang\_vel(3)+proj\_gravity(3)+cmd(3)+joint\_pos(12)+joint\_vel(12)+last\_action(16) | 49 → ×5 历史 = **245** |
| 教师 `critic` | 上述 + base\_lin\_vel(3)+joint\_effort(12)+height\_scanner(17×11)                    | **251**              |
| 动作          | 12 腿关节 + 4 轮                                                                       | **16**               |

### 文件结构

```
tasks/locomotion/
├── agents/
│   ├── rsl_rl_distillation_cfg.py   # 教师 PPO runner + 蒸馏 runner（obs_groups 在此）
│   └── student_teacher.py           # 教师模型 / 蒸馏模型 / MSE 训练步（教学级参考实现）
├── mdp/                             # 奖励 / 课程 / 速度指令 / 观测（移植自旧仓库）
└── robots/geesun_dog/lingsi_d30w/
    ├── __init__.py                  # 注册 Rough-Teacher / Rough-Blind-Distill 两个任务
    └── velocity_env_cfg.py          # 单一环境：两组观测 + 全地形 + 奖励/课程
assets/robots/
├── unitree.py                       # GEESUN_DOG_CFG + URDF→USD 转换
└── unitree_actuators.py             # D30W / GeesunDog 执行器模型
doc/teacher_student_distillation.md  # 完整框架文档
```

### 训练命令

阶段一 · 训练特权教师（PPO）：

```bash
./unitree_rl_lab.sh -t --task Unitree-GeesunDog-LingsiD30W-Rough-Teacher \
    --num_envs 4096 --max_iterations 50000
```

阶段二 · 蒸馏盲走学生：

```bash
./unitree_rl_lab.sh -t --task Unitree-GeesunDog-LingsiD30W-Rough-Blind-Distill \
    --num_envs 4096 --max_iterations 50000 \
    --checkpoint logs/rsl_rl/unitree_geesun_lingsi_d30w_teacher_student/<时间戳>/model_<iter>.pt
```

推理 / Sim-to-Real 部署：

```bash
./unitree_rl_lab.sh -p --task Unitree-GeesunDog-LingsiD30W-Rough-Blind-Distill \
    --checkpoint logs/rsl_rl/unitree_geesun_lingsi_d30w_teacher_student/<时间戳>/model_<iter>.pt
```

部署时只需学生网络（本体感知输入），特权观测 `critic` 组完全不需要。

### 关键设计决策

1. **单一环境、两组观测**：教师和学生共用一份奖励/课程，仅 `obs_groups` 不同，避免两套环境漂移。
2. **共享实验名**：教师与蒸馏共用 `experiment_name`，蒸馏自动在同一 `logs/rsl_rl/<name>/` 下找到教师 checkpoint，并续用教师的课程 sidecar。
3. **学生 5 步历史**：用历史窗口在观测层面补偿 `base_lin_vel` 缺失，让学生能从 proprioception 推断速度。
4. **`hidden_dims`** **对齐**：教师 PPO actor 与蒸馏 `teacher_hidden_dims` 必须一致（`[512,256,128]`），否则教师 checkpoint 无法加载。

