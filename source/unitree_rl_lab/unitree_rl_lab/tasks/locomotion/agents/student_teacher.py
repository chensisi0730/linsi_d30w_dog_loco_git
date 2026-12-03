"""Teacher-student distillation reference implementation (self-contained, pure PyTorch).

This module spells out, in readable code, the two core boxes of the pipeline diagram:

* ``TeacherActorCritic``      -- 阶段一 · 教师模型（特权 Actor-Critic，PPO 训练）。
* ``StudentTeacherDistill``   -- 阶段二 · 蒸馏模型（盲走 Student + 冻结 Teacher）。
* ``distill_train_step``      -- 阶段二 · MSE 行为克隆的训练步。

Notes
-----
* Production training actually uses the equivalent classes already shipped with
  ``rsl_rl`` (``ActorCritic`` / ``StudentTeacher`` / ``Distillation``), wired up through
  ``agents/rsl_rl_distillation_cfg.py`` and validated end-to-end. This file is a
  *teaching-grade mirror* of those classes, one-to-one in logic, so each stage of the
  diagram can be read and unit-tested standalone (``python student_teacher.py``).

* Observation shapes for the lingsi_d30w task (see ``robots/geesun_dog/lingsi_d30w``):

  - 盲走 ``policy`` (student): ang_vel(3) + proj_gravity(3) + commands(3)
    + joint_pos(12) + joint_vel(12) + last_action(16) = 49 -> x5 history = 245.
  - 特权 ``critic`` (teacher): the above plus base_lin_vel(3) + joint_effort(12)
    + height_scanner(17x11=187) = 251.
  - actions: 12 leg joints + 4 wheels = 16.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(
    in_dim: int,
    out_dim: int,
    hidden_dims: tuple[int, ...] | list[int],
    activation: str,
) -> nn.Sequential:
    """Small MLP: linear -> activation repeated, with a linear head."""
    act = nn.ELU if activation == "elu" else (nn.ReLU if activation == "relu" else nn.Tanh)
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(act())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class TeacherActorCritic(nn.Module):
    """阶段一 · 特权教师模型（Actor-Critic）。

    The actor reads the *privileged* ``critic`` observation group (base linear velocity
    + height scan + joint effort), so the trained actor is a privileged teacher. The critic
    is used only for PPO value estimation and is discarded after distillation.
    """

    def __init__(
        self,
        num_priv_obs: int,
        num_actions: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
    ) -> None:
        super().__init__()
        # Shared trunk is NOT used here: actor and critic are separate MLPs (matches rsl_rl).
        self.actor = _mlp(num_priv_obs, num_actions, hidden_dims, activation)
        self.critic = _mlp(num_priv_obs, 1, hidden_dims, activation)
        # Diagonal Gaussian action noise (independent per action dimension).
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))

    def act(self, priv_obs: torch.Tensor) -> torch.Tensor:
        """Sample an action from the stochastic policy (used for PPO rollouts)."""
        mean = self.actor(priv_obs)
        dist = torch.distributions.Normal(mean, self.std.expand_as(mean))
        return dist.sample()

    def act_inference(self, priv_obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action (mean) -- this is what becomes the teacher supervision."""
        return self.actor(priv_obs)

    def evaluate(self, priv_obs: torch.Tensor) -> torch.Tensor:
        """Value estimate V(s) for the PPO critic."""
        return self.critic(priv_obs)

    def actor_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only the actor weights (what the distillation stage loads)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith("actor.")}


class StudentTeacherDistill(nn.Module):
    """阶段二 · 蒸馏模型（盲走 Student + 冻结 Teacher）。

    * ``student``: blind proprioception -> actions (the deployable network).
    * ``teacher``: privileged -> actions (frozen, provides the supervision target).
    """

    def __init__(
        self,
        num_student_obs: int,
        num_teacher_obs: int,
        num_actions: int,
        student_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        teacher_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.student = _mlp(num_student_obs, num_actions, student_hidden_dims, activation)
        self.teacher = _mlp(num_teacher_obs, num_actions, teacher_hidden_dims, activation)
        # Freeze the teacher and keep it in eval mode.
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def load_teacher_from_ppo(self, ppo_state_dict: dict[str, torch.Tensor]) -> None:
        """Load the teacher from a teacher-PPO checkpoint.

        The PPO checkpoint stores ``actor.*`` / ``critic.*`` (and optional normalizer) keys.
        We keep only ``actor.*`` and re-key it onto ``teacher``. Teacher hidden dims MUST
        match the teacher PPO actor dims (both ``[512, 256, 128]`` here).
        """
        teacher_sd = {k.replace("actor.", ""): v for k, v in ppo_state_dict.items() if k.startswith("actor.")}
        if not teacher_sd:
            raise ValueError("No 'actor.*' keys found in the provided PPO state dict.")
        self.teacher.load_state_dict(teacher_sd, strict=True)
        self.teacher.eval()

    def student_forward(self, blind_obs: torch.Tensor) -> torch.Tensor:
        """Blind proprioception -> student action (trainable)."""
        return self.student(blind_obs)

    @torch.no_grad()
    def teacher_forward(self, priv_obs: torch.Tensor) -> torch.Tensor:
        """Privileged observation -> frozen teacher action (supervision target)."""
        return self.teacher(priv_obs)


def distill_train_step(
    model: StudentTeacherDistill,
    optimizer: torch.optim.Optimizer,
    blind_obs: torch.Tensor,
    priv_obs: torch.Tensor,
    loss_fn=F.mse_loss,
    max_grad_norm: float = 1.0,
) -> float:
    """One behaviour-cloning (MSE) update of the student toward the frozen teacher.

    Returns the behaviour loss of this step.
    """
    student_action = model.student_forward(blind_obs)
    teacher_action = model.teacher_forward(priv_obs)  # no_grad
    loss = loss_fn(student_action, teacher_action)

    optimizer.zero_grad()
    loss.backward()
    # Only the student learns; the teacher is frozen (requires_grad_=False already).
    nn.utils.clip_grad_norm_(model.student.parameters(), max_grad_norm)
    optimizer.step()
    return loss.item()


if __name__ == "__main__":
    # ---- Standalone smoke test (no Isaac Sim needed). ----
    NUM_STUDENT_OBS = 245   # 49 proprioceptive dims x 5-step history
    NUM_TEACHER_OBS = 251   # privileged: + lin_vel(3) + effort(12) + height_scan(187)
    NUM_ACTIONS = 16        # 12 leg joints + 4 wheels
    BATCH = 8

    torch.manual_seed(0)

    print("== 阶段一 · 教师模型 ==")
    teacher_ppo = TeacherActorCritic(NUM_TEACHER_OBS, NUM_ACTIONS)
    priv = torch.randn(BATCH, NUM_TEACHER_OBS)
    print(f"  actor output (inference): {tuple(teacher_ppo.act_inference(priv).shape)}")
    print(f"  actor output (sampled)  : {tuple(teacher_ppo.act(priv).shape)}")
    print(f"  critic output           : {tuple(teacher_ppo.evaluate(priv).shape)}")
    print(f"  actor params            : {sum(p.numel() for p in teacher_ppo.actor.parameters())}")

    print("\n== 阶段二 · 蒸馏模型 + MSE 训练步 ==")
    distill = StudentTeacherDistill(NUM_STUDENT_OBS, NUM_TEACHER_OBS, NUM_ACTIONS)
    # Simulate loading the frozen teacher from the teacher-PPO checkpoint.
    distill.load_teacher_from_ppo(teacher_ppo.state_dict())
    print(f"  student params          : {sum(p.numel() for p in distill.student.parameters())}")
    print(f"  teacher frozen          : {not any(p.requires_grad for p in distill.teacher.parameters())}")

    blind = torch.randn(BATCH, NUM_STUDENT_OBS)
    opt = torch.optim.Adam(distill.student.parameters(), lr=1e-3)
    loss = distill_train_step(distill, opt, blind, priv)
    print(f"  behaviour loss (MSE)    : {loss:.6f}")
    print("\nAll stages OK.")
