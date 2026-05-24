from typing import Dict, List, Optional

import numpy as np

from leo_pe.env import PursuitEvasionEnv
from leo_pe.solver.riccati import zero_sum_feedback_controls


def _statistical_candidate_actions(env: PursuitEvasionEnv, rng: np.random.Generator, count: int = 64) -> np.ndarray:
    actions = [env.zero_action().astype(np.float64)]
    for scale in (-2.0, -1.0, 1.0, 2.0):
        actions.append(np.full(env.action_dim, scale, dtype=np.float64))
    for dim in range(env.action_dim):
        for value in (-2.0, 2.0):
            action = np.zeros(env.action_dim, dtype=np.float64)
            action[dim] = value
            actions.append(action)
    while len(actions) < count:
        actions.append(rng.normal(0.0, 1.4, size=env.action_dim))
    return np.asarray(actions[:count], dtype=np.float64)


def _predicted_evader_control(env: PursuitEvasionEnv, state: np.ndarray, raw_action: np.ndarray) -> np.ndarray:
    r_e_hat, _, q_hat, s_hat, _, _, _ = env._decode_action(np.asarray(raw_action, dtype=np.float32))
    p_mat = env._game_P(r_e_hat, q_hat, s_hat)
    _, u_e = zero_sum_feedback_controls(
        state,
        p_mat,
        env.B_p,
        env.B_e,
        env.R_p,
        r_e_hat,
        max_norm_p=env.cfg.max_accel_p,
        max_norm_e=env.cfg.max_accel_e,
    )
    return np.asarray(u_e, dtype=np.float64)


def _control_jacobian(env: PursuitEvasionEnv, state: np.ndarray, raw_action: np.ndarray, eps: float = 1e-2) -> np.ndarray:
    base = _predicted_evader_control(env, state, raw_action)
    cols = []
    for idx in range(env.action_dim):
        shifted = np.asarray(raw_action, dtype=np.float64).copy()
        shifted[idx] += eps
        cols.append((_predicted_evader_control(env, state, shifted) - base) / eps)
    return np.asarray(cols, dtype=np.float64).T


def run_svsf_proxy_episode(
    env: PursuitEvasionEnv,
    rng: Optional[np.random.Generator] = None,
    gain: float = 0.75,
    boundary: float = 0.35,
    measurement_noise: float = 0.04,
    update_period: int = 12,
) -> Dict:
    """SVSF-style proxy estimator for comparison.

    The estimator only uses observed evader acceleration from the previous
    transition and a local sensitivity model. It is intended as a transparent
    proxy baseline, not as an exact reproduction of any published IMM-SVSF
    pipeline.
    """
    rng = rng or np.random.default_rng()
    obs, reset_info = env.reset()
    estimate = env.zero_action().astype(np.float64)
    states: List[np.ndarray] = [env.x.copy()]
    distances: List[float] = [float(np.linalg.norm(env.x[:3]))]
    pursuer_fuel: List[float] = [0.0]
    evader_fuel: List[float] = [0.0]
    final_info: Dict = {}

    step_idx = 0
    while True:
        previous_state = env.x.copy()
        obs, reward, terminated, truncated, info = env.step(estimate.astype(np.float32))
        if step_idx % max(int(update_period), 1) == 0:
            observed = np.asarray(info["u_e"], dtype=np.float64)
            if measurement_noise > 0:
                observed = observed + rng.normal(0.0, measurement_noise * env.cfg.max_accel_e, size=observed.shape)
            predicted = _predicted_evader_control(env, previous_state, estimate)
            residual = observed - predicted
            jac = _control_jacobian(env, previous_state, estimate)
            raw_correction = np.linalg.pinv(jac, rcond=1e-3) @ (boundary * np.tanh(residual / max(boundary, 1e-6)))
            estimate = np.clip(estimate + gain * raw_correction, -8.0, 8.0)
        states.append(env.x.copy())
        distances.append(float(info["distance"]))
        pursuer_fuel.append(float(info["pursuer_fuel"]))
        evader_fuel.append(float(info["evader_fuel"]))
        final_info = info
        step_idx += 1
        if terminated or truncated:
            break

    return {
        "trajectory": np.array(states, dtype=np.float64),
        "distances": np.array(distances, dtype=np.float64),
        "pursuer_fuel": np.array(pursuer_fuel, dtype=np.float64),
        "evader_fuel": np.array(evader_fuel, dtype=np.float64),
        "intercepted": bool(final_info.get("intercepted", False)),
        "terminal_distance": float(distances[-1]),
        "steps": int(len(states) - 1),
        "true_params": reset_info.get("true_params", None),
        "final_info": final_info,
    }


def run_mle_grid_episode(
    env: PursuitEvasionEnv,
    rng: Optional[np.random.Generator] = None,
    candidate_count: int = 24,
    score_decay: float = 0.97,
    measurement_noise: float = 0.03,
    update_period: int = 12,
) -> Dict:
    rng = rng or np.random.default_rng()
    obs, reset_info = env.reset()
    candidates = _statistical_candidate_actions(env, rng, count=candidate_count)
    scores = np.zeros(len(candidates), dtype=np.float64)
    action = env.zero_action().astype(np.float64)
    states: List[np.ndarray] = [env.x.copy()]
    distances: List[float] = [float(np.linalg.norm(env.x[:3]))]
    pursuer_fuel: List[float] = [0.0]
    evader_fuel: List[float] = [0.0]
    final_info: Dict = {}

    step_idx = 0
    while True:
        previous_state = env.x.copy()
        obs, reward, terminated, truncated, info = env.step(action.astype(np.float32))
        if step_idx % max(int(update_period), 1) == 0:
            observed = np.asarray(info["u_e"], dtype=np.float64)
            if measurement_noise > 0:
                observed = observed + rng.normal(0.0, measurement_noise * env.cfg.max_accel_e, size=observed.shape)
            for idx, candidate in enumerate(candidates):
                predicted = _predicted_evader_control(env, previous_state, candidate)
                scores[idx] = score_decay * scores[idx] + float(np.mean((observed - predicted) ** 2))
            action = candidates[int(np.argmin(scores))].copy()
        states.append(env.x.copy())
        distances.append(float(info["distance"]))
        pursuer_fuel.append(float(info["pursuer_fuel"]))
        evader_fuel.append(float(info["evader_fuel"]))
        final_info = info
        step_idx += 1
        if terminated or truncated:
            break

    return {
        "trajectory": np.array(states, dtype=np.float64),
        "distances": np.array(distances, dtype=np.float64),
        "pursuer_fuel": np.array(pursuer_fuel, dtype=np.float64),
        "evader_fuel": np.array(evader_fuel, dtype=np.float64),
        "intercepted": bool(final_info.get("intercepted", False)),
        "terminal_distance": float(distances[-1]),
        "steps": int(len(states) - 1),
        "true_params": reset_info.get("true_params", None),
        "final_info": final_info,
    }


def run_lms_inverse_episode(
    env: PursuitEvasionEnv,
    rng: Optional[np.random.Generator] = None,
    gain: float = 0.45,
    damping: float = 0.15,
    measurement_noise: float = 0.03,
    update_period: int = 12,
) -> Dict:
    rng = rng or np.random.default_rng()
    obs, reset_info = env.reset()
    estimate = env.zero_action().astype(np.float64)
    states: List[np.ndarray] = [env.x.copy()]
    distances: List[float] = [float(np.linalg.norm(env.x[:3]))]
    pursuer_fuel: List[float] = [0.0]
    evader_fuel: List[float] = [0.0]
    final_info: Dict = {}

    step_idx = 0
    while True:
        previous_state = env.x.copy()
        obs, reward, terminated, truncated, info = env.step(estimate.astype(np.float32))
        if step_idx % max(int(update_period), 1) == 0:
            observed = np.asarray(info["u_e"], dtype=np.float64)
            if measurement_noise > 0:
                observed = observed + rng.normal(0.0, measurement_noise * env.cfg.max_accel_e, size=observed.shape)
            predicted = _predicted_evader_control(env, previous_state, estimate)
            residual = observed - predicted
            jac = _control_jacobian(env, previous_state, estimate)
            normal = jac.T @ jac + damping * np.eye(env.action_dim)
            step = np.linalg.solve(normal, jac.T @ residual)
            estimate = np.clip(estimate + gain * step, -8.0, 8.0)
        states.append(env.x.copy())
        distances.append(float(info["distance"]))
        pursuer_fuel.append(float(info["pursuer_fuel"]))
        evader_fuel.append(float(info["evader_fuel"]))
        final_info = info
        step_idx += 1
        if terminated or truncated:
            break

    return {
        "trajectory": np.array(states, dtype=np.float64),
        "distances": np.array(distances, dtype=np.float64),
        "pursuer_fuel": np.array(pursuer_fuel, dtype=np.float64),
        "evader_fuel": np.array(evader_fuel, dtype=np.float64),
        "intercepted": bool(final_info.get("intercepted", False)),
        "terminal_distance": float(distances[-1]),
        "steps": int(len(states) - 1),
        "true_params": reset_info.get("true_params", None),
        "final_info": final_info,
    }
