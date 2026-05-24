import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from leo_pe.agents import PPOAgent
from leo_pe.env import PursuitEvasionEnv
from leo_pe.utils.config import EnvConfig, PPOConfig
from test import build_env_config


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(
        description="Train a constant R_E estimator with CEM policy-search reinforcement learning."
    )
    parser.add_argument("--iterations", type=int, default=45)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--elite-frac", type=float, default=0.2)
    parser.add_argument("--episodes-per-candidate", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=str, default="experiments/02_CEM_R_LEO/01_model_and_training")
    parser.add_argument("--init-std", type=float, default=1.5)
    parser.add_argument("--min-std", type=float, default=0.03)
    parser.add_argument(
        "--selection-relative-weight",
        type=float,
        default=0.0,
        help="Extra CEM selection penalty for mean relative matrix-parameter error.",
    )

    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--horizon-steps", type=int, default=defaults.horizon_steps)
    parser.add_argument("--mean-motion", type=float, default=defaults.mean_motion)
    parser.add_argument("--dynamics-model", type=str, default=defaults.dynamics_model,
                        choices=["hcw", "double_integrator"])
    parser.add_argument("--scalar-r-e", action="store_true")
    parser.add_argument("--estimate-target", type=str, default=defaults.estimate_target,
                        choices=["R", "Q", "S", "RQ", "RS", "QS", "RQS"])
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


def evaluate_action(env_cfg: EnvConfig, action: np.ndarray, seed: int, episodes: int) -> Dict:
    env = PursuitEvasionEnv(env_cfg, seed=seed)
    returns: List[float] = []
    terminal_distances: List[float] = []
    errors: List[float] = []
    rel_errors: List[float] = []
    log_errors: List[float] = []
    successes: List[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        ep_return = 0.0
        final_info = None
        while True:
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            final_info = info
            if terminated or truncated:
                break
        returns.append(float(ep_return))
        terminal_distances.append(float(final_info["distance"]))
        abs_error = np.abs(final_info["pred_params"] - final_info["true_params"])
        rel_error = abs_error / np.maximum(np.abs(final_info["true_params"]), 1e-9)
        errors.append(float(np.mean(abs_error)))
        rel_errors.append(float(np.mean(rel_error)))
        log_errors.append(float(final_info["param_mse_log"]))
        successes.append(float(final_info["intercepted"]))
    return {
        "return": float(np.mean(returns)),
        "terminal_distance": float(np.mean(terminal_distances)),
        "abs_param_error": float(np.mean(errors)),
        "relative_param_error": float(np.mean(rel_errors)),
        "log_param_mse": float(np.mean(log_errors)),
        "success_rate": float(np.mean(successes)),
    }


def save_constant_policy(path: Path, env: PursuitEvasionEnv, raw_action: np.ndarray) -> None:
    agent = PPOAgent(env.obs_dim, env.action_dim, PPOConfig())
    with torch.no_grad():
        for param in agent.net.parameters():
            param.zero_()
        agent.net.actor_mean.bias.copy_(torch.as_tensor(raw_action, dtype=torch.float32))
        agent.net.log_std.fill_(-5.0)
    agent.save(path)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    env_cfg = build_env_config(args)
    probe_env = PursuitEvasionEnv(env_cfg, seed=args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mean = np.zeros(probe_env.action_dim, dtype=np.float64)
    std = np.full(probe_env.action_dim, args.init_std, dtype=np.float64)
    elite_count = max(2, int(round(args.population * args.elite_frac)))
    logs = []
    best = {"score": -np.inf, "action": mean.copy(), "metrics": {}}

    for iteration in range(1, args.iterations + 1):
        actions = rng.normal(mean, std, size=(args.population, probe_env.action_dim))
        records = []
        for idx, action in enumerate(actions):
            metrics = evaluate_action(
                env_cfg,
                action.astype(np.float32),
                seed=args.seed + 1000 * iteration + idx,
                episodes=args.episodes_per_candidate,
            )
            score = metrics["return"] - args.selection_relative_weight * metrics["relative_param_error"]
            metrics["selection_score"] = float(score)
            records.append((score, action, metrics))
        records.sort(key=lambda item: item[0], reverse=True)
        elites = np.array([item[1] for item in records[:elite_count]], dtype=np.float64)
        mean = 0.8 * np.mean(elites, axis=0) + 0.2 * mean
        std = np.maximum(np.std(elites, axis=0), args.min_std)

        if records[0][0] > best["score"]:
            best = {"score": records[0][0], "action": records[0][1].copy(), "metrics": records[0][2]}

        _, pred_params, _, _, pred_r_params, pred_q_diag, pred_s_diag = probe_env._decode_action(mean)
        log = {
            "iteration": iteration,
            "mean_return": float(np.mean([r[2]["return"] for r in records])),
            "mean_selection_score": float(np.mean([r[0] for r in records])),
            "elite_selection_score": float(np.mean([r[0] for r in records[:elite_count]])),
            "best_selection_score": float(records[0][0]),
            "best_return": float(records[0][2]["return"]),
            "policy_raw_action": mean.tolist(),
            "policy_pred_params": pred_params.tolist(),
            "policy_pred_r_e_diag": pred_r_params.tolist(),
            "policy_pred_q_diag": pred_q_diag.tolist(),
            "policy_pred_s_diag": pred_s_diag.tolist(),
            "policy_std": std.tolist(),
            "best_metrics": records[0][2],
        }
        logs.append(log)
        print(json.dumps(log, ensure_ascii=False))

    final_metrics = evaluate_action(
        env_cfg,
        mean.astype(np.float32),
        seed=args.seed + 999_001,
        episodes=max(args.episodes_per_candidate, 3),
    )
    best_metrics = evaluate_action(
        env_cfg,
        np.asarray(best["action"], dtype=np.float32),
        seed=args.seed + 999_101,
        episodes=max(args.episodes_per_candidate, 3),
    )
    final_score = final_metrics["return"] - args.selection_relative_weight * final_metrics["relative_param_error"]
    best_score = best_metrics["return"] - args.selection_relative_weight * best_metrics["relative_param_error"]
    final_metrics["selection_score"] = float(final_score)
    best_metrics["selection_score"] = float(best_score)
    if best_score >= final_score:
        saved_action = np.asarray(best["action"], dtype=np.float32)
        saved_source = "best_sample"
        saved_metrics = best_metrics
    else:
        saved_action = mean.astype(np.float32)
        saved_source = "final_mean"
        saved_metrics = final_metrics

    save_constant_policy(output_dir / "ppo_intent.pt", probe_env, saved_action)
    with open(output_dir / "policy_search_log.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)
    best_payload = {
        "score": float(best["score"]),
        "action": np.asarray(best["action"], dtype=float).tolist(),
        "metrics": best["metrics"],
    }
    with open(output_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "env_config": asdict(env_cfg),
                "args": vars(args),
                "best": best_payload,
                "final_mean_metrics": final_metrics,
                "saved_policy_source": saved_source,
                "saved_policy_metrics": saved_metrics,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("[OK] saved policy-search RL model to %s" % (output_dir / "ppo_intent.pt"))


if __name__ == "__main__":
    main()
