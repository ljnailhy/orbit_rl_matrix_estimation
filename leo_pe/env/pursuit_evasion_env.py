from typing import Optional, Tuple, Dict
from dataclasses import asdict
import numpy as np

from leo_pe.env.hcw import double_integrator_matrices, hcw_matrices, propagate_spacecraft_rk4
from leo_pe.solver.riccati import solve_zero_sum_game_riccati, zero_sum_feedback_controls
from leo_pe.utils.config import EnvConfig


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """数值稳定 sigmoid。"""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def logit_np(y: np.ndarray) -> np.ndarray:
    """sigmoid 的稳定反函数。"""
    y = np.asarray(y, dtype=np.float64)
    y = np.clip(y, 1e-6, 1.0 - 1e-6)
    return np.log(y / (1.0 - y))


def limit_norm_np(u: np.ndarray, max_norm: float) -> np.ndarray:
    u = np.nan_to_num(np.asarray(u, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(u))
    if norm > max_norm:
        u = u / (norm + 1e-12) * max_norm
    return u


def far_to_near_activity(distance: float, activation_distance: float, width: float) -> float:
    width = max(float(width), 1e-6)
    return float(1.0 / (1.0 + np.exp((float(distance) - float(activation_distance)) / width)))


class PursuitEvasionEnv:
    """不完全信息追逃零和微分博弈环境。

    关键设定与参考论文保持一致：
        X_PE = X_P - X_E
        X_dot_PE = A X_PE + B U_P - B U_E
        J = 1/2 X(tf)^T S X(tf)
          + 1/2 int [X^T Q X + U_P^T R_P U_P - U_E^T R_E U_E] dt

    与论文不同的是：
        论文用 IMM-SVSF 估计目标未知参数；本代码用 PPO 估计。

    本版本不做策略/模式切换。为了更清楚地体现预测代价矩阵的价值，默认把
    论文 Assumption 2 的 R_E = r_E I_3 扩展为三轴对角矩阵：
        R_E = diag(r_x, r_y, r_z)
    PPO 动作为 3 维原始参数，经 sigmoid 区间映射后得到 R_E_hat。
    Q、S、R_P 在追击方控制器中视为已知。
    """

    def __init__(self, config: Optional[EnvConfig] = None, seed: Optional[int] = None):
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        if self.cfg.dynamics_model == "double_integrator":
            self.A, self.B = double_integrator_matrices()
        elif self.cfg.dynamics_model == "hcw":
            self.A, self.B = hcw_matrices(self.cfg.mean_motion)
        else:
            raise ValueError("Unknown dynamics_model: %s" % self.cfg.dynamics_model)
        self.estimate_target = "".join(dict.fromkeys(self.cfg.estimate_target.upper()))
        if not self.estimate_target or any(ch not in "RQS" for ch in self.estimate_target):
            raise ValueError("estimate_target must contain one or more of R, Q, S")
        self.action_dim = self._param_dim()

        # X_PE = X_P - X_E => X_dot = A X + B U_P - B U_E
        self.B_p = self.B
        self.B_e = -self.B

        self.base_q_diag = np.asarray(self.cfg.fixed_q_diag, dtype=np.float64)
        self.base_s_diag = np.asarray(self.cfg.fixed_s_diag, dtype=np.float64)
        self.Q = np.diag(self.base_q_diag)
        self.S = np.diag(self.base_s_diag)
        self.R_p = self.cfg.pursuer_control_weight * np.eye(3, dtype=np.float64)

        self.obs_dim = self.cfg.history_len * 6 + self.cfg.history_len * 3 + 1
        self.reset()

    def _sample_initial_state(self) -> np.ndarray:
        """采样初始 X_PE = X_P - X_E。"""
        if self.cfg.initial_layout == "opposed":
            x_p, x_e = self._sample_initial_pair()
            return (x_p - x_e).astype(np.float64)
        direction = np.array(
            [
                1.0 + self.rng.normal(0.0, 0.18),
                self.rng.normal(0.0, 0.35),
                self.rng.normal(0.0, 0.22),
            ],
            dtype=np.float64,
        )
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        distance = self.cfg.initial_position_scale * self.rng.uniform(0.85, 1.15)
        pos = distance * direction
        tangent = self.rng.normal(0.0, 1.0, size=3)
        tangent = tangent - direction * float(np.dot(tangent, direction))
        tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
        inward_speed = self.cfg.initial_velocity_scale * self.rng.uniform(0.6, 1.1)
        tangent_speed = 0.35 * self.cfg.initial_velocity_scale * self.rng.uniform(-1.0, 1.0)
        vel = -inward_speed * direction + tangent_speed * tangent
        return np.concatenate([pos, vel]).astype(np.float64)

    def _sample_initial_pair(self) -> Tuple[np.ndarray, np.ndarray]:
        """Sample absolute local LVLH states for a far opposed chase scenario."""
        if self.cfg.initial_layout != "opposed":
            x_rel = self._sample_initial_state()
            x_e = np.zeros(6, dtype=np.float64)
            return x_e + x_rel, x_e

        p_pos = np.asarray(self.cfg.pursuer_initial_position, dtype=np.float64).copy()
        e_pos = np.asarray(self.cfg.evader_initial_position, dtype=np.float64).copy()
        jitter = float(self.cfg.initial_position_jitter)
        if jitter > 0:
            p_pos += self.rng.normal(0.0, jitter, size=3)
            e_pos += self.rng.normal(0.0, jitter, size=3)
        rel_pos = p_pos - e_pos
        rel_dir = rel_pos / max(float(np.linalg.norm(rel_pos)), 1e-9)
        tangent = self.rng.normal(0.0, 1.0, size=3)
        tangent = tangent - rel_dir * float(np.dot(tangent, rel_dir))
        tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
        closing_speed = float(self.cfg.initial_closing_speed) * self.rng.uniform(0.8, 1.2)
        tangential_speed = float(self.cfg.initial_tangential_speed) * self.rng.uniform(-1.0, 1.0)
        rel_vel = -closing_speed * rel_dir + tangential_speed * tangent
        center_vel = self.rng.normal(0.0, 0.15 * self.cfg.initial_velocity_scale, size=3)
        e_vel = center_vel + 0.25 * tangential_speed * tangent
        p_vel = e_vel + rel_vel
        return (
            np.concatenate([p_pos, p_vel]).astype(np.float64),
            np.concatenate([e_pos, e_vel]).astype(np.float64),
        )

    def _param_dim(self) -> int:
        dim = 0
        if "R" in self.estimate_target:
            dim += 3 if self.cfg.estimate_diag_r_e else 1
        if "Q" in self.estimate_target:
            dim += 6
        if "S" in self.estimate_target:
            dim += 6
        return dim

    def _param_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        lows = []
        highs = []
        if "R" in self.estimate_target:
            lows.extend([self.cfg.r_e_min] * (3 if self.cfg.estimate_diag_r_e else 1))
            highs.extend([self.cfg.r_e_max] * (3 if self.cfg.estimate_diag_r_e else 1))
        if "Q" in self.estimate_target:
            lows.extend([self.cfg.q_min] * 6)
            highs.extend([self.cfg.q_max] * 6)
        if "S" in self.estimate_target:
            lows.extend([self.cfg.s_min] * 6)
            highs.extend([self.cfg.s_max] * 6)
        return np.asarray(lows, dtype=np.float64), np.asarray(highs, dtype=np.float64)

    def _profile_from_distance(self, distance: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if not self.cfg.enable_mode_switching:
            r_params = np.asarray(self.cfg.fixed_r_e_diag, dtype=np.float64) if self.cfg.estimate_diag_r_e else np.array([self.cfg.fixed_r_e_scalar], dtype=np.float64)
            return r_params, self.base_q_diag.copy(), self.base_s_diag.copy(), 0

        far_threshold, near_threshold = self.cfg.mode_switch_distances
        if distance > far_threshold:
            mode_index = 0
        elif distance > near_threshold:
            mode_index = 1
        else:
            mode_index = 2

        r_diag = np.asarray(self.cfg.mode_r_e_diags[mode_index], dtype=np.float64)
        r_params = r_diag if self.cfg.estimate_diag_r_e else np.array([float(np.mean(r_diag))], dtype=np.float64)
        q_diag = np.clip(self.base_q_diag * float(self.cfg.mode_q_scales[mode_index]), self.cfg.q_min, self.cfg.q_max)
        s_diag = np.clip(self.base_s_diag * float(self.cfg.mode_s_scales[mode_index]), self.cfg.s_min, self.cfg.s_max)
        return r_params, q_diag, s_diag, mode_index

    def _true_param_vector(self) -> np.ndarray:
        parts = []
        if "R" in self.estimate_target:
            parts.append(np.asarray(self.true_r_params, dtype=np.float64).reshape(-1))
        if "Q" in self.estimate_target:
            parts.append(np.asarray(self.true_q_diag, dtype=np.float64).reshape(-1))
        if "S" in self.estimate_target:
            parts.append(np.asarray(self.true_s_diag, dtype=np.float64).reshape(-1))
        return np.concatenate(parts).astype(np.float64)

    def _update_active_profile(self) -> None:
        distance = float(np.linalg.norm(self.x[:3]))
        self.true_r_params, self.true_q_diag, self.true_s_diag, self.mode_index = self._profile_from_distance(distance)
        self.r_e_true = float(np.mean(self.true_r_params))
        self.R_e = self._params_to_matrix(self.true_r_params)
        self.true_Q = np.diag(self.true_q_diag)
        self.true_S = np.diag(self.true_s_diag)
        self.true_params = self._true_param_vector()

    def _params_to_matrix(self, params: np.ndarray) -> np.ndarray:
        params = np.asarray(params, dtype=np.float64).reshape(-1)
        if self.cfg.estimate_diag_r_e:
            return np.diag(params)
        return float(params[0]) * np.eye(3, dtype=np.float64)

    def _sample_evader_parameter(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """生成真实目标未知参数，并形成 R_E。"""
        if self.cfg.use_fixed_evader_type:
            true_params = np.asarray(self.cfg.fixed_r_e_diag, dtype=np.float64) if self.cfg.estimate_diag_r_e else np.array([self.cfg.fixed_r_e_scalar], dtype=np.float64)
        else:
            size = 3 if self.cfg.estimate_diag_r_e else 1
            true_params = self.rng.uniform(self.cfg.r_e_min, self.cfg.r_e_max, size=size).astype(np.float64)
        r_e = float(np.mean(true_params))
        R_e = self._params_to_matrix(true_params)
        return r_e, R_e, true_params

    def fixed_intent_action(self) -> np.ndarray:
        """完全信息基准：返回与真实 fixed R_E 完全对应的动作。"""
        self._update_active_profile()
        params = self.true_params
        lows, highs = self._param_bounds()
        unit = (params - lows) / np.maximum(highs - lows, 1e-9)
        raw = logit_np(unit)
        return raw.astype(np.float32)

    def zero_action(self) -> np.ndarray:
        """退化基线：sigmoid(0)=0.5，对应代价区间中点估计。"""
        return np.zeros(self.action_dim, dtype=np.float32)

    def _decode_action(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """PPO 原始动作 -> R_E_hat。"""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] != self.action_dim:
            raise ValueError("action must have shape (%d,), got %s" % (self.action_dim, action.shape))
        lows, highs = self._param_bounds()
        unit = sigmoid_np(action)
        pred_params = lows + unit * (highs - lows)
        pred_params = np.clip(pred_params, lows, highs)
        idx = 0
        r_dim = 3 if self.cfg.estimate_diag_r_e else 1
        r_params = self.true_r_params.copy()
        q_diag = self.true_q_diag.copy()
        s_diag = self.true_s_diag.copy()
        if "R" in self.estimate_target:
            r_params = pred_params[idx:idx + r_dim]
            idx += r_dim
        if "Q" in self.estimate_target:
            q_diag = pred_params[idx:idx + 6]
            idx += 6
        if "S" in self.estimate_target:
            s_diag = pred_params[idx:idx + 6]
        R_e_hat = self._params_to_matrix(r_params)
        Q_hat = np.diag(q_diag)
        S_hat = np.diag(s_diag)
        return R_e_hat, pred_params, Q_hat, S_hat, r_params, q_diag, s_diag

    def _get_obs(self) -> np.ndarray:
        hist = np.array(self.history, dtype=np.float64)
        if self.cfg.obs_noise_std > 0:
            hist = hist + self.rng.normal(0.0, self.cfg.obs_noise_std, size=hist.shape)
        if self.cfg.obs_position_noise_std > 0:
            hist[:, :3] += self.rng.normal(0.0, self.cfg.obs_position_noise_std, size=hist[:, :3].shape)
        if self.cfg.obs_velocity_noise_std > 0:
            hist[:, 3:] += self.rng.normal(0.0, self.cfg.obs_velocity_noise_std, size=hist[:, 3:].shape)
        hist_norm = hist.copy()
        hist_norm[:, :3] /= self.cfg.distance_scale
        hist_norm[:, 3:] /= self.cfg.velocity_scale

        ctrl = np.array(self.control_history, dtype=np.float64) / max(self.cfg.max_accel_p, 1e-6)
        progress = np.array([self.t / max(self.cfg.horizon_steps, 1)], dtype=np.float64)
        return np.concatenate([hist_norm.reshape(-1), ctrl.reshape(-1), progress]).astype(np.float32)

    def reset(self) -> Tuple[np.ndarray, Dict]:
        self.t = 0
        # X_PE = X_P - X_E. 这里显式维护 X_P 与 X_E，避免可视化时再用
        # +/-0.5 X_PE 人为构造两条完全对称轨迹。控制律仍由相对状态 X_PE 决定。
        if self.cfg.initial_layout == "opposed":
            self.x_p, self.x_e = self._sample_initial_pair()
            self.x = self.x_p - self.x_e
        else:
            self.x = self._sample_initial_state()
            self.x_e = np.zeros(6, dtype=np.float64)
            self.x_p = self.x_e + self.x
        self._update_active_profile()
        self.history = [self.x.copy() for _ in range(self.cfg.history_len)]
        self.control_history = [np.zeros(3, dtype=np.float64) for _ in range(self.cfg.history_len)]
        self.pursuer_fuel = 0.0
        self.evader_fuel = 0.0
        self.trajectory = [self.x.copy()]
        self.pursuer_trajectory = [self.x_p.copy()]
        self.evader_trajectory = [self.x_e.copy()]
        self.mode_history = [int(self.mode_index)]
        self.pursuer_controls = []
        self.evader_controls = []
        self.evader_activity_history = []
        info = {
            "true_params": self.true_params.copy(),
            "true_r_e": self.r_e_true,
            "true_r_e_diag": self.true_r_params.copy(),
            "true_q_diag": self.true_q_diag.copy(),
            "true_s_diag": self.true_s_diag.copy(),
            "mode_index": int(self.mode_index),
            "config": asdict(self.cfg),
        }
        return self._get_obs(), info

    def _remaining_horizon(self) -> int:
        remaining_episode = max(self.cfg.horizon_steps - self.t, 1)
        return max(1, min(int(self.cfg.riccati_planning_steps), remaining_episode))

    def _game_P(self, R_e: np.ndarray, Q: np.ndarray, S: np.ndarray) -> np.ndarray:
        remaining = self._remaining_horizon()
        P_seq = solve_zero_sum_game_riccati(
            self.A, self.B_p, self.B_e, Q, self.R_p, R_e, S, self.cfg.dt, remaining
        )
        return P_seq[0]

    def _evader_nominal_control(self) -> np.ndarray:
        """Deterministic nominal patrol acceleration before the target is alerted."""
        amp = float(self.cfg.evader_nominal_accel)
        if amp <= 0:
            return np.zeros(3, dtype=np.float64)
        phase = 2.0 * np.pi * float(self.t) / max(float(self.cfg.horizon_steps), 1.0)
        patrol = amp * np.array(
            [
                np.sin(phase + 0.35),
                0.75 * np.cos(0.8 * phase - 0.20),
                0.45 * np.sin(1.25 * phase + 1.10),
            ],
            dtype=np.float64,
        )
        return limit_norm_np(patrol, min(amp, self.cfg.max_accel_e))

    def _evader_escape_bias(self) -> np.ndarray:
        """Explicit evasive acceleration away from the pursuer in the LVLH frame."""
        pos = np.asarray(self.x[:3], dtype=np.float64)
        vel = np.asarray(self.x[3:], dtype=np.float64)
        rel_dir = pos / max(float(np.linalg.norm(pos)), 1e-9)
        lateral = np.cross(rel_dir, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        if float(np.linalg.norm(lateral)) < 1e-8:
            lateral = np.cross(rel_dir, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        lateral = lateral / max(float(np.linalg.norm(lateral)), 1e-9)
        raw = -self.cfg.max_accel_e * rel_dir
        raw += 0.25 * self.cfg.max_accel_e * lateral
        raw += float(self.cfg.evader_escape_velocity_gain) * vel
        return limit_norm_np(raw, self.cfg.max_accel_e)

    def _evader_control(self) -> np.ndarray:
        """目标/逃逸星使用真实 R_E 计算自己的鞍点控制。"""
        P = self._game_P(self.R_e, self.true_Q, self.true_S)
        _, u_e = zero_sum_feedback_controls(
            self.x, P, self.B_p, self.B_e, self.R_p, self.R_e,
            max_norm_p=self.cfg.max_accel_p, max_norm_e=self.cfg.max_accel_e
        )
        distance = float(np.linalg.norm(self.x[:3]))
        near_activity = far_to_near_activity(
            distance, self.cfg.evader_activation_distance, self.cfg.evader_activation_width
        )
        activity = float(self.cfg.evader_far_activity) + (1.0 - float(self.cfg.evader_far_activity)) * near_activity
        nominal = self._evader_nominal_control()
        escape_bias = self._evader_escape_bias()
        escape_gain = float(np.clip(self.cfg.evader_escape_gain, 0.0, 1.0))
        evasive = limit_norm_np((1.0 - escape_gain) * u_e + escape_gain * escape_bias, self.cfg.max_accel_e)
        self.last_evader_activity = float(activity)
        return limit_norm_np((1.0 - activity) * nominal + activity * evasive, self.cfg.max_accel_e)

    def _pursuer_closing_guidance(self) -> np.ndarray:
        """Long-range PD closing guidance in the same relative LVLH frame as the game state."""
        if self.cfg.pursuer_guidance_gain <= 0:
            return np.zeros(3, dtype=np.float64)
        pos = np.asarray(self.x[:3], dtype=np.float64)
        vel = np.asarray(self.x[3:], dtype=np.float64)
        raw = -float(self.cfg.pursuer_guidance_position_gain) * pos
        raw -= float(self.cfg.pursuer_guidance_velocity_gain) * vel
        return limit_norm_np(float(self.cfg.pursuer_guidance_gain) * raw, self.cfg.max_accel_p)

    def _pursuer_control(self, R_e_hat: np.ndarray, Q_hat: np.ndarray, S_hat: np.ndarray) -> np.ndarray:
        """追击星使用 PPO 估计的 R_E_hat 计算追击控制。"""
        P = self._game_P(R_e_hat, Q_hat, S_hat)
        u_p, u_e_hat = zero_sum_feedback_controls(
            self.x, P, self.B_p, self.B_e, self.R_p, R_e_hat,
            max_norm_p=self.cfg.max_accel_p, max_norm_e=self.cfg.max_accel_e
        )
        if self.cfg.evader_compensation_gain > 0:
            u_p = u_p + self.cfg.evader_compensation_gain * u_e_hat
        guidance = self._pursuer_closing_guidance()
        if np.any(guidance):
            u_p = u_p + guidance
        u_p = limit_norm_np(u_p, self.cfg.max_accel_p)
        return u_p

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self._update_active_profile()
        active_mode = int(self.mode_index)
        R_e_hat, pred_params, Q_hat, S_hat, pred_r_params, pred_q_diag, pred_s_diag = self._decode_action(action)

        u_e = self._evader_control()
        u_p = self._pursuer_control(R_e_hat, Q_hat, S_hat)
        self.evader_controls.append(u_e.copy())
        self.pursuer_controls.append(u_p.copy())
        self.evader_activity_history.append(float(getattr(self, "last_evader_activity", 0.0)))

        # 分别推进追击星与逃逸星，然后由 X_PE = X_P - X_E 得到相对状态。
        # 这样动画中的两颗卫星是真实由各自 HCW 动力学推进得到的，不再是人为镜像。
        x_p_next = propagate_spacecraft_rk4(self.x_p, u_p, self.A, self.B, self.cfg.dt)
        x_e_next = propagate_spacecraft_rk4(self.x_e, u_e, self.A, self.B, self.cfg.dt)
        x_next = x_p_next - x_e_next
        if self.cfg.process_noise_std > 0:
            x_next += self.rng.normal(0.0, self.cfg.process_noise_std, size=6)
            x_p_next = x_e_next + x_next
        if self.cfg.process_position_noise_std > 0 or self.cfg.process_velocity_noise_std > 0:
            process_noise = np.concatenate(
                [
                    self.rng.normal(0.0, self.cfg.process_position_noise_std, size=3),
                    self.rng.normal(0.0, self.cfg.process_velocity_noise_std, size=3),
                ]
            )
            x_next += process_noise
            x_p_next = x_e_next + x_next

        self.pursuer_fuel += float(np.linalg.norm(u_p) * self.cfg.dt)
        self.evader_fuel += float(np.linalg.norm(u_e) * self.cfg.dt)
        self.x_p = x_p_next.astype(np.float64)
        self.x_e = x_e_next.astype(np.float64)
        self.x = x_next.astype(np.float64)
        self.t += 1
        self.history.pop(0)
        self.history.append(self.x.copy())
        self.control_history.pop(0)
        self.control_history.append(u_p.copy())
        self.trajectory.append(self.x.copy())
        self.pursuer_trajectory.append(self.x_p.copy())
        self.evader_trajectory.append(self.x_e.copy())
        self.mode_history.append(active_mode)

        distance = float(np.linalg.norm(self.x[:3]))
        velocity_norm = float(np.linalg.norm(self.x[3:]))
        param_error = float(np.mean((np.log(pred_params + 1e-6) - np.log(self.true_params + 1e-6)) ** 2))
        control_cost = float(np.linalg.norm(u_p) ** 2)

        reward = -distance / self.cfg.distance_scale
        reward -= 0.05 * velocity_norm / self.cfg.velocity_scale
        reward -= self.cfg.fuel_weight * control_cost
        reward -= self.cfg.identification_weight * param_error

        intercepted = distance <= self.cfg.intercept_radius
        timeout = self.t >= self.cfg.horizon_steps
        terminated = bool(intercepted)
        truncated = bool(timeout and not intercepted)
        if intercepted:
            reward += self.cfg.terminal_bonus
        elif timeout:
            reward -= distance / self.cfg.distance_scale
        if terminated or truncated:
            reward -= (
                self.cfg.identification_weight
                * self.cfg.terminal_identification_multiplier
                * self.cfg.horizon_steps
                * param_error
            )

        info = {
            "distance": distance,
            "velocity_norm": velocity_norm,
            "u_p": u_p.copy(),
            "u_e": u_e.copy(),
            "pursuer_fuel": self.pursuer_fuel,
            "evader_fuel": self.evader_fuel,
            "pred_params": pred_params.copy(),
            "true_params": self.true_params.copy(),
            "pred_r_e": float(np.mean(pred_r_params)),
            "true_r_e": float(np.mean(self.true_r_params)),
            "pred_r_e_diag": pred_r_params.copy(),
            "true_r_e_diag": self.true_r_params.copy(),
            "pred_q_diag": pred_q_diag.copy(),
            "true_q_diag": self.true_q_diag.copy(),
            "pred_s_diag": pred_s_diag.copy(),
            "true_s_diag": self.true_s_diag.copy(),
            "mode_index": int(self.mode_index),
            "param_mse_log": param_error,
            "intercepted": intercepted,
            "trajectory": np.array(self.trajectory, dtype=np.float64),
            "pursuer_trajectory": np.array(self.pursuer_trajectory, dtype=np.float64),
            "evader_trajectory": np.array(self.evader_trajectory, dtype=np.float64),
            "mode_history": np.array(self.mode_history, dtype=np.int64),
            "pursuer_controls": np.array(self.pursuer_controls, dtype=np.float64),
            "evader_controls": np.array(self.evader_controls, dtype=np.float64),
            "evader_activity": float(getattr(self, "last_evader_activity", 0.0)),
            "evader_activity_history": np.array(self.evader_activity_history, dtype=np.float64),
            "evader_activation_distance": float(self.cfg.evader_activation_distance),
        }
        return self._get_obs(), float(reward), terminated, truncated, info
