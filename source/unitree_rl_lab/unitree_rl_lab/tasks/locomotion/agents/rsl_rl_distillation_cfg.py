"""Teacher-student distillation runner configs for the GeesunDog ``lingsi_d30w`` wheel-legged task.

Two-stage Sim-to-Real pipeline (see ``doc/teacher_student_distillation.md``):

* ``GeosunDogTeacherPPORunnerCfg`` -- privileged PPO teacher. The actor is trained on the
  ``critic`` observation group (``base_lin_vel`` + ``height_scanner`` + ``joint_effort``), so the
  resulting actor is the *privileged teacher*.
* ``GeosunDogDistillRunnerCfg`` -- blind student distilled from the frozen teacher by behaviour
  cloning (MSE). The student reads only the ``policy`` group (blind proprioception) while the
  teacher reads the ``critic`` group.

Both share ``experiment_name`` so the distillation run auto-discovers the teacher checkpoint in
``logs/rsl_rl/<experiment_name>/`` (pass ``--checkpoint`` to point at a specific ``model_*.pt``).
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

# Shared experiment name: the teacher checkpoint and the curriculum sidecar files live here.
_EXPERIMENT_NAME = "unitree_geesun_lingsi_d30w_teacher_student"


@configclass
class GeosunDogTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Privileged PPO teacher: actor + critic both read the ``critic`` observation group."""

    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = _EXPERIMENT_NAME

    # Teacher: the actor is trained on the privileged "critic" group (so it becomes the teacher).
    obs_groups = {"policy": ["critic"], "critic": ["critic"]}

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class GeosunDogDistillRunnerCfg(RslRlDistillationRunnerCfg):
    """Blind student distilled from the frozen privileged teacher via MSE behaviour cloning."""

    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = _EXPERIMENT_NAME

    # Student policy -> blind proprioception ("policy"); teacher -> privileged ("critic").
    obs_groups = {"policy": ["policy"], "teacher": ["critic"]}

    policy = RslRlDistillationStudentTeacherCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        student_obs_normalization=False,
        teacher_obs_normalization=False,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],  # must match the teacher PPO actor
        activation="elu",
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
        max_grad_norm=1.0,
        loss_type="mse",
    )
