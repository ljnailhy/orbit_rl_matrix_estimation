from dataclasses import dataclass
from typing import Tuple


@dataclass
class EnvConfig:
    """追逃微分博弈环境参数。

    本版本保留参考论文的核心设定：
    1. 相对状态定义为 X_PE = X_P - X_E；
    2. 相对动力学为 X_dot_PE = A X_PE + B U_P - B U_E；
    3. 不考虑策略/模式切换；
    4. Q、S、R_P 已知，目标未知信息为逃逸方控制代价矩阵 R_E；
    5. PPO 预测 R_E 的参数，用强化学习替代 IMM-SVSF 的参数估计环节。

    默认使用 HCW/CW 轨道相对运动模型，确保追击星和逃逸星都是动态轨道目标。
    """

    dynamics_model: str = "hcw"  # hcw 或 double_integrator；默认使用轨道相对运动模型
    dt: float = 5.0
    horizon_steps: int = 700
    mean_motion: float = 0.00113  # LEO 量级平均角速度，rad/s

    # 双方最大控制加速度保持同量级，贴近一追一逃卫星能力基本一致的设定。
    # 这里让物理上限完全一致，追逃差异主要来自代价矩阵而非硬件性能碾压。
    max_accel_p: float = 0.18
    max_accel_e: float = 0.18

    # 零和 LQ 微分博弈中的已知矩阵。
    # 参考论文中 Q、S、R_P 已知，未知目标参数为 R_E。
    pursuer_control_weight: float = 1.0e6  # R_P = weight * I_3
    fixed_q_diag: Tuple[float, float, float, float, float, float] = (6.0, 6.0, 4.0, 0.8, 0.8, 0.6)
    fixed_s_diag: Tuple[float, float, float, float, float, float] = (30.0, 30.0, 20.0, 3.0, 3.0, 2.0)
    evader_compensation_gain: float = 0.85
    pursuer_guidance_gain: float = 1.05
    pursuer_guidance_position_gain: float = 1.6e-5
    pursuer_guidance_velocity_gain: float = 3.0e-2
    evader_far_activity: float = 0.0
    evader_activation_distance: float = 1800.0
    evader_activation_width: float = 350.0
    evader_nominal_accel: float = 0.012
    evader_escape_gain: float = 0.25
    evader_escape_velocity_gain: float = 0.020
    q_min: float = 0.2
    q_max: float = 10.0
    s_min: float = 1.0
    s_max: float = 60.0

    # 目标真实未知参数。默认从论文的标量假设扩展为三轴对角矩阵：
    # R_E = diag(r_x, r_y, r_z)，更容易体现代价矩阵估计价值。
    estimate_target: str = "R"  # R, Q, S, RQ, RS, QS, or RQS
    estimate_diag_r_e: bool = True
    fixed_r_e_scalar: float = 1.4e6
    fixed_r_e_diag: Tuple[float, float, float] = (1.15e6, 1.55e6, 2.05e6)
    r_e_min: float = 1.0e6
    r_e_max: float = 2.2e6

    # 更大初始相对距离，使轨道追逃过程更有挑战性。
    intercept_radius: float = 120.0
    initial_position_scale: float = 1500.0
    initial_velocity_scale: float = 0.025
    initial_layout: str = "opposed"
    pursuer_initial_position: Tuple[float, float, float] = (3200.0, -1800.0, -300.0)
    evader_initial_position: Tuple[float, float, float] = (-900.0, 1300.0, 900.0)
    initial_position_jitter: float = 60.0
    initial_closing_speed: float = 0.16
    initial_tangential_speed: float = 0.04
    history_len: int = 4
    process_noise_std: float = 0.0
    obs_noise_std: float = 0.0
    process_position_noise_std: float = 0.02
    process_velocity_noise_std: float = 1.0e-5
    obs_position_noise_std: float = 15.0
    obs_velocity_noise_std: float = 0.002

    # PPO 奖励权重。
    identification_weight: float = 12.0
    terminal_identification_multiplier: float = 0.0
    fuel_weight: float = 0.005
    terminal_bonus: float = 30.0
    distance_scale: float = 2500.0
    velocity_scale: float = 1.0

    # 短时域滚动零和 Riccati。长时域零和 Riccati 容易数值发散。
    riccati_planning_steps: int = 2

    # fixed 模式用于完全信息基准；训练时默认设为 False，随机采样 r_E。
    use_fixed_evader_type: bool = True

    # 距离触发的逃逸方模式切换。打开后，真实 R_E/Q/S 会随相对距离改变。
    enable_mode_switching: bool = False
    mode_switch_distances: Tuple[float, float] = (1300.0, 550.0)
    mode_r_e_diags: Tuple[Tuple[float, float, float], ...] = (
        (1.90e6, 1.70e6, 2.10e6),
        (1.35e6, 1.45e6, 1.80e6),
        (0.95e6, 1.20e6, 1.55e6),
    )
    mode_q_scales: Tuple[float, ...] = (0.8, 1.0, 1.25)
    mode_s_scales: Tuple[float, ...] = (0.8, 1.0, 1.3)


@dataclass
class PPOConfig:
    """PPO 训练参数。"""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    policy_lr: float = 3e-4
    value_lr: float = 1e-3
    train_epochs: int = 8
    minibatch_size: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dim: int = 128


@dataclass
class TD3Config:
    """TD3 settings for continuous matrix-parameter prediction."""

    gamma: float = 0.98
    tau: float = 0.01
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    hidden_dim: int = 128
    batch_size: int = 128
    replay_capacity: int = 80000
    policy_delay: int = 2
    target_policy_noise: float = 0.20
    target_noise_clip: float = 0.50
    action_limit: float = 6.0
