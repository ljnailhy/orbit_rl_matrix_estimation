import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from leo_pe.agents import TD3Agent
from leo_pe.env import PursuitEvasionEnv
from leo_pe.utils.config import EnvConfig, TD3Config
from test import build_env_config


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(description="Train TD3 to estimate continuous cost-matrix parameters.")
    parser.add_argument("--episodes", type=int, default=220)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--output-dir", type=str, default="experiments/td3/01_model_and_training")
    parser.add_argument("--exploration-noise-start", type=float, default=0.90)
    parser.add_argument("--exploration-noise-end", type=float, default=0.08)
    parser.add_argument("--td3-relative-error-weight", type=float, default=700.0)
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--horizon-steps", type=int, default=defaults.horizon_steps)
    parser.add_argument("--mean-motion", type=float, default=defaults.mean_motion)
    parser.add_argument("--dynamics-model", type=str, default=defaults.dynamics_model, choices=["hcw", "double_integrator"])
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


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env_cfg = build_env_config(args)
    td3_cfg = TD3Config()
    env = PursuitEvasionEnv(env_cfg, seed=args.seed)
    agent = TD3Agent(env.obs_dim, env.action_dim, td3_cfg, device=args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = []
    pbar = trange(args.episodes, desc="td3 episodes")
    for ep in pbar:
        frac = max(0.0, 1.0 - ep / max(args.episodes - 1, 1))
        noise_std = args.exploration_noise_end + (args.exploration_noise_start - args.exploration_noise_end) * frac
        obs, _ = env.reset()
        ep_return = 0.0
        ep_env_return = 0.0
        final_info = None
        actor_losses = []
        critic_losses = []
        min_distance = float(np.linalg.norm(env.x[:3]))

        while True:
            action = agent.act(obs, noise_std=noise_std)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            rel_error = np.abs(info["pred_params"] - info["true_params"]) / np.maximum(np.abs(info["true_params"]), 1e-9)
            shaped_reward = reward - args.td3_relative_error_weight * float(np.mean(rel_error))
            agent.replay.add(obs, action, shaped_reward, next_obs, done)
            stats = agent.update()
            if "critic_loss" in stats:
                critic_losses.append(float(stats["critic_loss"]))
            if stats.get("actor_loss") is not None:
                actor_losses.append(float(stats["actor_loss"]))
            obs = next_obs
            ep_return += shaped_reward
            ep_env_return += reward
            min_distance = min(min_distance, float(info["distance"]))
            final_info = info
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
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else None,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else None,
            "loss": float(np.mean(critic_losses)) if critic_losses else None,
            "exploration_noise": float(noise_std),
        }
        logs.append(log)
        recent = logs[-20:]
        pbar.set_postfix({
            "ret": "%.1f" % np.mean([x["return"] for x in recent]),
            "succ": "%.2f" % np.mean([x["intercepted"] for x in recent]),
            "rel": "%.3f" % np.mean([x["relative_param_error"] for x in recent]),
        })

    agent.save(output_dir / "td3_agent.pt")
    with open(output_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)
    with open(output_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump({"env_config": asdict(env_cfg), "td3_config": asdict(td3_cfg), "args": vars(args)}, f, indent=2, ensure_ascii=False)
    print("[OK] saved TD3 model to %s" % (output_dir / "td3_agent.pt"))


if __name__ == "__main__":
    main()
