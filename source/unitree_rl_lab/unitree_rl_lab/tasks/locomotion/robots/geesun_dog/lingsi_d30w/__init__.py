"""Gym registrations for the GeesunDog ``lingsi_d30w`` (D30W wheel-legged) teacher-student task.

Two tasks share ONE environment definition (``velocity_env_cfg.RobotEnvCfg``), which always
computes two observation groups:

- ``policy`` -- blind proprioception (the deployable student input), 5-step history.
- ``critic`` -- privileged (``base_lin_vel`` + ``height_scanner`` + ``joint_effort``), the teacher.

The *runner* ``obs_groups`` mapping decides which group feeds which network:

===================  ==============================================  ========================
task id               runner ``obs_groups``                           purpose
===================  ==============================================  ========================
``...-Rough-Teacher`` ``{"policy": ["critic"], "critic": ["critic"]}``  privileged PPO teacher
``...-Rough-Blind-Distill`` ``{"policy": ["policy"], "teacher": ["critic"]}``  blind student distill
===================  ==============================================  ========================

See ``doc/teacher_student_distillation.md`` for the full pipeline and training commands.
"""

import gymnasium as gym

_BASE = "Unitree-GeesunDog-LingsiD30W"
_CFG = f"{__name__}.velocity_env_cfg"
_AGENTS = "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_distillation_cfg"


gym.register(
    id=f"{_BASE}-Rough-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_CFG}:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{_CFG}:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:GeosunDogTeacherPPORunnerCfg",
    },
)

gym.register(
    id=f"{_BASE}-Rough-Blind-Distill",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_CFG}:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{_CFG}:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:GeosunDogDistillRunnerCfg",
    },
)
