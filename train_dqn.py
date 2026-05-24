import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import torch
from tqdm import trange

from leo_pe.agents import DQNAgent
from leo_pe.env import PursuitEvasionEnv
from leo_pe.env.pursuit_evasion_env import logit_np
from leo_pe.utils.config import EnvConfig
from test import build_env_config


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(description="Train DQN to select a discrete cost-matrix hypothesis.")
    parser.add_argument("--episodes", type=int, default=260)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", type=str, default="experiments/01_DQN_R_LEO_main/01_model_and_training")
    parser.add_argument("--epsilon-start", type=float, default=0.45)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--candidate-noise", type=float, default=0.45)
    parser.add_argument("--include-oracle-candidate", action="store_true",
                        help="Include the exact fixed-matrix candidate. Off by default to make learning non-trivial.")
    parser.add_argument("--dqn-relative-error-weight", type=float, default=250.0,
                        help="Extra DQN shaping penalty on relative matrix-parameter error.")
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--horizon-steps", type=int, default=defaults.horizon_steps)
    parser.add_argument("--mean-motion", type=float, default=defaults.mean_motion)
    parser.add_argument("--dynamics-model", type=str, default=defaults.dynamics_model,
                        choices=["hcw", "double_integrator"])
    parser.add_argument("--estimate-target", type=str, default=defaults.estimate_target,
                        choices=["R", "Q", "S", "RQ", "RS", "QS", "RQS"])
    parser.add_argument("--scalar-r-e", action="store_true")
    parser.add_argument("--fixed-r-e", type=float, default=defaults.fixed_r_e_scalar)
    parser.add_argument("--fixed-r-e-diag", type=float, nargs=3, default=list(defaults.fixed_r_e_diag))
    parser.add_argument("--r-e-min", type=float, default=defaults.r_e_min)
    parser.add_argument("--r-e-max", type=float, default=defaults.r_e_max)
    parser.add_argument("--pursuer-control-weight", type=float, default=defaults.pursuer_control_weight)
    parser.add_argument("--max-accel-p", type=float, default=defaults.max_accel_p)
    parser.add_argument("--max-accel-e", type=float, default=defaults.max_accel_e)
    parser.add_argument("--initial-position-scale", type=float, default=defaults.initial_position_scale)
    parser.add_argument("--initial-velocity-scale", type=float, default=defaults.initial_velocity_scale)
    parser.add_argument("--initial-layout", type=str, default=defaults.initial_layout, choices=["opposed", "random"])
    parser.add_argument("--pursuer-initial-position", type=float, nargs=3, default=list(defaults.pursuer_initial_position))
    parser.add_argument("--evader-initial-position", type=float, nargs=3, default=list(defaults.evader_initial_position))
    parser.add_argument("--initial-position-jitter", type=float, default=defaults.initial_position_jitter)
    parser.add_argument("--initial-closing-speed", type=float, default=defaults.initial_closing_speed)
    parser.add_argument("--initial-tangential-speed", type=float, default=defaults.initial_tangential_speed)
    parser.add_argument("--intercept-radius", type=float, default=defaults.intercept_radius)
    parser.add_argument("--riccati-planning-steps", type=int, default=defaults.riccati_planning_steps)
    parser.add_argument("--identification-weight", type=float, default=defaults.identification_weight)
    parser.add_argument("--terminal-identification-multiplier", type=float, default=defaults.terminal_identification_multiplier)
    parser.add_argument("--fuel-weight", type=float, default=defaults.fuel_weight)
    parser.add_argument("--evader-compensation-gain", type=float, default=defaults.evader_compensation_gain)
    parser.add_argument("--pursuer-guidance-gain", type=float, default=defaults.pursuer_guidance_gain)
    parser.add_argument("--pursuer-guidance-position-gain", type=float, default=defaults.pursuer_guidance_position_gain)
    parser.add_argument("--pursuer-guidance-velocity-gain", type=float, default=defaults.pursuer_guidance_velocity_gain)
    parser.add_argument("--evader-far-activity", type=float, default=defaults.evader_far_activity)
    parser.add_argument("--evader-activation-distance", type=float, default=defaults.evader_activation_distance)
    parser.add_argument("--evader-activation-width", type=float, default=defaults.evader_activation_width)
    parser.add_argument("--evader-nominal-accel", type=float, default=defaults.evader_nominal_accel)
    parser.add_argument("--evader-escape-gain", type=float, default=defaults.evader_escape_gain)
    parser.add_argument("--evader-escape-velocity-gain", type=float, default=defaults.evader_escape_velocity_gain)
    parser.add_argument("--process-position-noise-std", type=float, default=defaults.process_position_noise_std)
    parser.add_argument("--process-velocity-noise-std", type=float, default=defaults.process_velocity_noise_std)
    parser.add_argument("--obs-position-noise-std", type=float, default=defaults.obs_position_noise_std)
    parser.add_argument("--obs-velocity-noise-std", type=float, default=defaults.obs_velocity_noise_std)
    parser.add_argument("--enable-mode-switching", action="store_true")
    parser.add_argument("--mode-switch-distances", type=float, nargs=2, default=list(defaults.mode_switch_distances))
    return parser.parse_args()


def compose_param_vector(env: PursuitEvasionEnv, r_params: np.ndarray, q_diag: np.ndarray, s_diag: np.ndarray) -> np.ndarray:
    parts = []
    if "R" in env.estimate_target:
        parts.append(np.asarray(r_params, dtype=np.float64).reshape(-1))
    if "Q" in env.estimate_target:
        parts.append(np.asarray(q_diag, dtype=np.float64).reshape(-1))
    if "S" in env.estimate_target:
        parts.append(np.asarray(s_diag, dtype=np.float64).reshape(-1))
    return np.concatenate(parts)


def raw_from_params(env: PursuitEvasionEnv, params: np.ndarray) -> np.ndarray:
    lows, highs = env._param_bounds()
    unit = (np.asarray(params, dtype=np.float64) - lows) / np.maximum(highs - lows, 1e-9)
    return logit_np(unit).astype(np.float32)


def build_candidate_actions(
    env: PursuitEvasionEnv,
    rng: np.random.Generator,
    noise: float,
    include_oracle_candidate: bool = False,
) -> np.ndarray:
    candidates: List[np.ndarray] = [env.zero_action()]
    distances = [env.cfg.initial_position_scale]
    if env.cfg.enable_mode_switching:
        far, near = env.cfg.mode_switch_distances
        distances = [far + 100.0, 0.5 * (far + near), max(10.0, near - 80.0)]

    for dist in distances:
        r_params, q_diag, s_diag, _ = env._profile_from_distance(float(dist))
        params = compose_param_vector(env, r_params, q_diag, s_diag)
        raw = raw_from_params(env, params)
        if include_oracle_candidate:
            candidates.append(raw)
        for _ in range(8):
            local_noise = rng.normal(0.0, noise, size=raw.shape)
            candidates.append((raw + local_noise).astype(np.float32))

    for _ in range(4):
        candidates.append(rng.normal(0.0, 1.2, size=env.action_dim).astype(np.float32))

    unique = []
    for action in candidates:
        if not any(np.allclose(action, old, atol=1e-4) for old in unique):
            unique.append(action)
    return np.asarray(unique, dtype=np.float32)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env_cfg = build_env_config(args)
    env = PursuitEvasionEnv(env_cfg, seed=args.seed)
    candidate_actions = build_candidate_actions(env, rng, args.candidate_noise, args.include_oracle_candidate)
    agent = DQNAgent(env.obs_dim, candidate_actions, device=args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = []
    pbar = trange(args.episodes, desc="dqn episodes")
    for ep in pbar:
        epsilon = args.epsilon_end + (args.epsilon_start - args.epsilon_end) * max(0.0, 1.0 - ep / max(args.episodes - 1, 1))
        obs, _ = env.reset()
        ep_return = 0.0
        ep_env_return = 0.0
        final_info = None
        action_counts = np.zeros(agent.action_count, dtype=int)
        losses = []
        min_distance = float(np.linalg.norm(env.x[:3]))

        while True:
            action, action_idx = agent.act(obs, epsilon=epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            rel_error = np.abs(info["pred_params"] - info["true_params"]) / np.maximum(np.abs(info["true_params"]), 1e-9)
            shaped_reward = reward - args.dqn_relative_error_weight * float(np.mean(rel_error))
            agent.replay.add(obs, action_idx, shaped_reward, next_obs, done)
            update_stats = agent.update()
            if "loss" in update_stats:
                losses.append(float(update_stats["loss"]))
            obs = next_obs
            ep_return += shaped_reward
            ep_env_return += reward
            min_distance = min(min_distance, float(info["distance"]))
            final_info = info
            action_counts[action_idx] += 1
            if done:
                break

        log = {
            "episode": ep + 1,
            "return": float(ep_return),
            "env_return": float(ep_env_return),
            "distance": float(final_info["distance"]),
            "min_distance": float(min_distance),
            "intercepted": bool(final_info["intercepted"]),
            "param_error": float(np.mean(np.abs(final_info["pred_params"] - final_info["true_params"]))),
            "relative_param_error": float(np.mean(
                np.abs(final_info["pred_params"] - final_info["true_params"])
                / np.maximum(np.abs(final_info["true_params"]), 1e-9)
            )),
            "param_mse_log": float(final_info["param_mse_log"]),
            "loss": float(np.mean(losses)) if losses else None,
            "epsilon": float(epsilon),
            "dominant_action": int(np.argmax(action_counts)),
        }
        logs.append(log)
        recent = logs[-20:]
        pbar.set_postfix({
            "ret": "%.1f" % np.mean([x["return"] for x in recent]),
            "succ": "%.2f" % np.mean([x["intercepted"] for x in recent]),
            "err": "%.1e" % np.mean([x["param_error"] for x in recent]),
        })

    agent.save(output_dir / "dqn_agent.pt")
    with open(output_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)
    with open(output_dir / "candidate_actions.json", "w", encoding="utf-8") as f:
        json.dump(candidate_actions.tolist(), f, indent=2)
    with open(output_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump({"env_config": asdict(env_cfg), "args": vars(args)}, f, indent=2, ensure_ascii=False)
    print("[OK] saved DQN model to %s" % (output_dir / "dqn_agent.pt"))


if __name__ == "__main__":
    main()
