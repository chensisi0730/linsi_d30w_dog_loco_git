"""Velocity-tracking locomotion task for the Geesun dog **lingsi_d30w** (D30W wheel-legged).

This file is the *single* environment definition shared by both stages of the Sim-to-Real
teacher-student distillation pipeline (see ``doc/teacher_student_distillation.md``):

* **Stage 1 (teacher)**  -- a privileged PPO policy trained on ``base_lin_vel`` +
  ``height_scanner`` (height ray scan) + ``joint_effort``. The actor is mapped onto the
  ``critic`` observation group via the runner's ``obs_groups`` (``{"policy": ["critic"], ...}``).
* **Stage 2 (student)** -- a *blind* policy trained by behaviour cloning (MSE) from the frozen
  teacher. The student only sees proprioception (``policy`` group: ang vel / projected gravity /
  velocity commands / joint pos / joint vel / last action, with a 5-step history) -- i.e. exactly
  what the physical robot can measure. ``base_lin_vel`` and ``height_scanner`` are deliberately
  absent from ``policy`` and only feed the teacher.

Robot: spawned from ``GEESUN_DOG_CFG`` (URDF converted to USD on demand). The base body is
``base_link`` and the four wheel links (``.*_wheel``) are the feet. The 12 leg joints are
position-controlled and the 4 wheel joints are velocity-servo driven (free rolling), so the
robot is a true wheel-legged platform rolling on all terrain.
"""

import math
import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

# Pin the asset variant before importing the shared asset module (that module freezes the variant
# into module-level constants on first import). This task is always lingsi_d30w, so an ambient
# GEESUN_DOG_VARIANT can never train the wrong robot.
os.environ["GEESUN_DOG_VARIANT"] = "lingsi_d30w"

from unitree_rl_lab.assets.robots.unitree import GEESUN_DOG_CFG as ROBOT_CFG  # noqa: E402
from unitree_rl_lab.assets.robots.unitree import ensure_geesun_dog_usd  # noqa: E402
from unitree_rl_lab.tasks.locomotion import mdp  # noqa: E402

# ---------------------------------------------------------------------------------------------
# lingsi_d30w traits (hard-coded; cf. GEESUN_DOG_VARIANT_SPECS["lingsi_d30w"])
# ---------------------------------------------------------------------------------------------
# The wheel links are the feet; the calves sit right above the wheels and must stay clear.
FOOT_BODY_NAMES = ".*_wheel"
# Position-controlled leg joints (the wheels are velocity-servo driven and excluded from the
# joint-space penalties so they are free to roll).
LEG_JOINT_NAMES = ["joint_(fr|fl|hr|hl)_(hip|thigh|calf)"]
WHEEL_JOINT_NAMES = ["joint_(fr|fl|hr|hl)_wheel"]

# ---------------------------------------------------------------------------------------------
# Verified default behaviour (all-terrain, free-rolling wheel-legged, gait shaping on).
# ---------------------------------------------------------------------------------------------
LEG_ACTION_SCALE = 0.35          # +-20 deg leg action range
WHEEL_ACTION_SCALE = 20.0        # free rolling (wheel lock would be 0.0)
FEET_SLIDE_WEIGHT = -0.5         # make dragging the wheels expensive
FEET_AIR_TIME_WEIGHT = 2.0       # a real step pays 4x
AIR_TIME_THRESHOLD = 0.02
CLEARANCE_TARGET_H = 0.19        # wheel centre height that clears a level-2 riser
LIN_VEL_LIMIT = 1.0              # course speed cap (m/s)
RAMP_SLOPE_RANGE = (0.0873, 0.4363)  # 5 deg -> 25 deg ramp curriculum (rad)

# Curriculum defaults (see the ablation history in the old repo; kept as verified constants).
FREEZE_LEVEL = 2                 # clamp terrain difficulty until the first climb is demonstrated
ADAPTIVE_LEVELS = True           # climb-driven terrain curriculum
ADAPT_CAP = -1                   # -1 = AUTO (infer start cap from the terrain-level sidecar)
ADAPT_PROMOTE = 0.55
ADAPT_DEMOTE = 0.25
ADAPT_COOLDOWN = 1500
ADAPT_INIT_COOLDOWN = -1
ADAPT_DEMOTE_WARMUP = 0
CMD_SHRINK = 0.0
ADAPT_SET_LEVELS = True

# Shared experiment name: teacher and student share the curriculum sidecar files so the student
# resumes the terrain/command curriculum exactly where the teacher left off.
EXPERIMENT_NAME = "unitree_geesun_lingsi_d30w_teacher_student"

# ---------------------------------------------------------------------------------------------
# All-terrain generator: stairs-up / stairs-down / flat / random rough / boxes / ramp.
# ---------------------------------------------------------------------------------------------
_STAIR_KW = dict(
    step_height_range=(0.02, 0.20),
    step_width=0.25,
    platform_width=2.0,
    border_width=1.0,
    holes=False,
)

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=12,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.25, **_STAIR_KW),
        "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.20, **_STAIR_KW),
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.10, grid_width=0.45, grid_height_range=(0.05, 0.20), platform_width=2.0
        ),
        "ramp_up": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=RAMP_SLOPE_RANGE, platform_width=2.0
        ),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with the wheel-legged robot."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.3), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-1, 1)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-LIN_VEL_LIMIT, LIN_VEL_LIMIT), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP (12 leg joints position + 4 wheel joints velocity)."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale=LEG_ACTION_SCALE,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
    )
    WheelVelocityAction = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        scale=WHEEL_ACTION_SCALE,
        use_default_offset=True,
        clip={".*": (-25.0, 25.0)},
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP.

    Two groups are always computed:

    * ``policy``  -- blind proprioception, the deployable student input (5-step history + noise).
    * ``critic``  -- privileged teacher input (``base_lin_vel`` + ``height_scanner`` +
      ``joint_effort``).

    Which group feeds the actor/critic/teacher is decided by the *runner* ``obs_groups`` mapping,
    not here (see ``agents/rsl_rl_distillation_cfg.py``).
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Blind proprioception (student input)."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged observations (teacher input): adds linear velocity, effort and height scan."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100))
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        # Privileged height scan. offset=0.5 yields base_z - hit_z - 0.5 in a terrain-varying
        # range (the 20 m ray OffsetCfg only raises the ray START and does not enter pos_w).
        height_scanner = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.5},
            clip=(-1.0, 1.0),
        )

    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.2}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.75, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # Climb reward (peak form): pays only for a NEW episode-high base height, so vibration earns 0.
    body_climb_progress = RewTerm(
        func=mdp.body_climb_progress_peak,
        weight=2.0,
        params={"command_name": "base_velocity", "min_command_speed": 0.15, "climb_speed_ref": 0.25},
    )

    # -- base
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    # joint-space penalties restricted to the position-controlled leg joints (wheels roll freely)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-0.001, params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}
    )
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    joint_torques = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    # -- robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)

    # -- feet (wheels are the feet)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=FEET_AIR_TIME_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
            "command_name": "base_velocity",
            "threshold": AIR_TIME_THRESHOLD,
        },
    )
    air_time_variance = RewTerm(
        func=mdp.air_time_variance_penalty,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES)},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=FEET_SLIDE_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODY_NAMES),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
        },
    )
    # swing-wheel clearance (air-gated so flat rolling does not collect free reward)
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_air,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODY_NAMES),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES),
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": CLEARANCE_TARGET_H,
            "command_name": "base_velocity",
            "min_command_speed": 0.1,
        },
    )

    # -- undesired contacts (calves/hips/thighs must stay clear of the ground)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip", ".*_thigh", ".*_calf"]),
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP (terrain + velocity command, advancing in sync)."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_vel_strict,
        params={
            "min_x_max_for_move_up": 0.1,
            "cmd_freeze_windows": 2,
            "forward_ok_ratio": 0.5,
            "demote_no_forward": False,
            "demote_warmup_windows": 2.0,
            "state_file": f"logs/rsl_rl/{EXPERIMENT_NAME}/terrain_levels_state.json",
        },
    )
    terrain_performance_by_type = CurrTerm(func=mdp.terrain_performance_by_type)
    terrain_levels_freeze = CurrTerm(func=mdp.freeze_terrain_levels, params={"max_level": FREEZE_LEVEL})
    stairs_adaptive = CurrTerm(
        func=mdp.adaptive_stairs_levels,
        params={
            "enabled": ADAPTIVE_LEVELS,
            "start_cap": ADAPT_CAP,
            "max_level": 9,
            "min_level": 0,
            "state_file": f"logs/rsl_rl/{EXPERIMENT_NAME}/terrain_levels_state.json",
            "promote_share": ADAPT_PROMOTE,
            "demote_share": ADAPT_DEMOTE,
            "cooldown_steps": ADAPT_COOLDOWN,
            "init_cooldown_steps": ADAPT_INIT_COOLDOWN,
            "demote_warmup_calls": ADAPT_DEMOTE_WARMUP,
            "up_terrain_name": "stairs_up",
            "set_levels": ADAPT_SET_LEVELS,
        },
    )
    stairs_updown = CurrTerm(func=mdp.stairs_updown_performance)
    lin_vel_cmd_levels = CurrTerm(
        func=mdp.gated_lin_vel_cmd_levels,
        params={
            "state_file": f"logs/rsl_rl/{EXPERIMENT_NAME}/curriculum_state.json",
            "lin_increment": 0.05,
            "yaw_increment": 0.1,
            "success_xy": 0.25,
            "success_yaw": 0.35,
            "min_success_rate": 0.80,
            "min_env_steps": 6000,
            "min_episodes": 4000,
            "hold": 1,
            "shrink_threshold": CMD_SHRINK,
            "shrink_hold": 2,
            "shrink_floor": 0.30,
            "forward_ok_ratio": 0.5,
        },
    )
    command_ranges = CurrTerm(func=mdp.velocity_command_ranges)


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # make sure the converted USD asset exists before the scene spawns the robot
        ensure_geesun_dog_usd()
        print(f"Geesun task: lingsi_d30w (wheel-legged, feet='{FOOT_BODY_NAMES}')", flush=True)

        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # update sensor update periods (tick at the control step)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # enable the terrain curriculum when the terrain-levels term is present
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    """Play (inference) configuration: a small fixed-terrain scene."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
