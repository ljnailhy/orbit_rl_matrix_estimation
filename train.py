import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import torch
from tqdm import trange

from leo_pe.env import PursuitEvasionEnv
from leo_pe.agents import PPOAgent
from leo_pe.utils.config import EnvConfig, PPOConfig


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(description="Train PPO to estimate target parameter r_E for LEO pursuit-evasion.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps-per-update", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--horizon-steps", type=int, default=defaults.horizon_steps)
    parser.add_argument("--mean-motion", type=float, default=defaults.mean_motion)
    parser.add_argument("--output-dir", type=str, default="experiments/00_PPO_legacy/01_model_and_training")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dynamics-model", type=str, default=defaults.dynamics_model,
                        choices=["double_integrator", "hcw"])
    parser.add_argument("--scalar-r-e", action="store_true",
                        help="Use the paper-style scalar R_E = r_E I_3 instead of the default diagonal R_E.")
    parser.add_argument("--estimate-target", type=str, default=defaults.estimate_target,
                        choices=["R", "Q", "S", "RQ", "RS", "QS", "RQS"])
    parser.add_argument("--fixed-evader-type", action="store_true",
                        help="Deprecated compatibility flag. Fixed r_E is now the default.")
    parser.add_argument("--randomize-evader-type", action="store_true",
                        help="Randomize r_E during training. Leave off for the thesis setting: fixed target cost matrix.")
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


def build_env_config(args) -> EnvConfig:
    return EnvConfig(
        dynamics_model=args.dynamics_model,
        dt=args.dt,
        horizon_steps=args.horizon_steps,
        mean_motion=args.mean_motion,
        max_accel_p=args.max_accel_p,
        max_accel_e=args.max_accel_e,
        fixed_r_e_scalar=args.fixed_r_e,
        fixed_r_e_diag=tuple(args.fixed_r_e_diag),
        estimate_diag_r_e=not args.scalar_r_e,
        estimate_target=args.estimate_target,
        r_e_min=args.r_e_min,
        r_e_max=args.r_e_max,
        pursuer_control_weight=args.pursuer_control_weight,
        intercept_radius=args.intercept_radius,
        initial_position_scale=args.initial_position_scale,
        initial_velocity_scale=args.initial_velocity_scale,
        initial_layout=args.initial_layout,
        pursuer_initial_position=tuple(args.pursuer_initial_position),
        evader_initial_position=tuple(args.evader_initial_position),
        initial_position_jitter=args.initial_position_jitter,
        initial_closing_speed=args.initial_closing_speed,
        initial_tangential_speed=args.initial_tangential_speed,
        riccati_planning_steps=args.riccati_planning_steps,
        identification_weight=args.identification_weight,
        terminal_identification_multiplier=args.terminal_identification_multiplier,
        fuel_weight=args.fuel_weight,
        evader_compensation_gain=args.evader_compensation_gain,
        pursuer_guidance_gain=args.pursuer_guidance_gain,
        pursuer_guidance_position_gain=args.pursuer_guidance_position_gain,
        pursuer_guidance_velocity_gain=args.pursuer_guidance_velocity_gain,
        evader_far_activity=args.evader_far_activity,
        evader_activation_distance=args.evader_activation_distance,
        evader_activation_width=args.evader_activation_width,
        evader_nominal_accel=args.evader_nominal_accel,
        evader_escape_gain=args.evader_escape_gain,
        evader_escape_velocity_gain=args.evader_escape_velocity_gain,
        process_position_noise_std=args.process_position_noise_std,
        process_velocity_noise_std=args.process_velocity_noise_std,
        obs_position_noise_std=args.obs_position_noise_std,
        obs_velocity_noise_std=args.obs_velocity_noise_std,
        enable_mode_switching=args.enable_mode_switching,
        mode_switch_distances=tuple(args.mode_switch_distances),
        use_fixed_evader_type=not args.randomize_evader_type,
    )


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env_cfg = build_env_config(args)
    ppo_cfg = PPOConfig()
    env = PursuitEvasionEnv(env_cfg, seed=args.seed)
    agent = PPOAgent(env.obs_dim, env.action_dim, ppo_cfg, device=args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump({"env_config": asdict(env_cfg), "ppo_config": asdict(ppo_cfg), "args": vars(args)}, f, indent=2, ensure_ascii=False)

    total_steps = 0
    episode_logs = []
    obs, _ = env.reset()
    ep_return = 0.0
    ep_len = 0

    pbar = trange(args.episodes, desc="episodes")
    for ep in pbar:
        obs, _ = env.reset()
        ep_return = 0.0
        ep_len = 0
        final_info = None
        update_stats_list = []

        while True:
            action, log_prob, value = agent.act(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store(obs, action, log_prob, reward, done, value)
            obs = next_obs
            ep_return += reward
            ep_len += 1
            total_steps += 1
            final_info = info

            if len(agent.buffer) >= args.steps_per_update:
                stats = agent.update(obs)
                if stats:
                    update_stats_list.append(stats)
            else:
                stats = {}

            if done:
                break

        log = {
            "episode": ep + 1,
            "return": float(ep_return),
            "length": ep_len,
            "distance": float(final_info["distance"]),
            "intercepted": bool(final_info["intercepted"]),
            "pursuer_fuel": float(final_info["pursuer_fuel"]),
            "evader_fuel": float(final_info["evader_fuel"]),
            "pred_r_e": float(final_info["pred_r_e"]),
            "true_r_e": float(final_info["true_r_e"]),
            "pred_r_e_diag": np.asarray(final_info["pred_r_e_diag"], dtype=float).tolist(),
            "true_r_e_diag": np.asarray(final_info["true_r_e_diag"], dtype=float).tolist(),
            "abs_r_e_error": float(np.mean(np.abs(final_info["pred_params"] - final_info["true_params"]))),
            "param_error": float(np.mean(np.abs(final_info["pred_params"] - final_info["true_params"]))),
            "relative_param_error": float(np.mean(
                np.abs(final_info["pred_params"] - final_info["true_params"])
                / np.maximum(np.abs(final_info["true_params"]), 1e-9)
            )),
            "param_mse_log": float(final_info["param_mse_log"]),
        }
        if update_stats_list:
            for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
                log[key] = float(np.mean([stats.get(key, np.nan) for stats in update_stats_list]))
        else:
            for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
                log[key] = None
        episode_logs.append(log)
        recent = episode_logs[-20:]
        pbar.set_postfix({
            "ret": f"{np.mean([x['return'] for x in recent]):.2f}",
            "dist": f"{np.mean([x['distance'] for x in recent]):.1f}",
            "succ": f"{np.mean([x['intercepted'] for x in recent]):.2f}",
            "re": f"{np.mean([x['pred_r_e'] for x in recent]):.3f}",
        })

        if (ep + 1) % 20 == 0:
            agent.save(output_dir / "ppo_intent.pt")
            with open(output_dir / "train_log.json", "w", encoding="utf-8") as f:
                json.dump(episode_logs, f, indent=2, ensure_ascii=False)

    # 处理最后未更新的 rollout。
    if len(agent.buffer) > 0:
        agent.update(obs)
    agent.save(output_dir / "ppo_intent.pt")
    with open(output_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(episode_logs, f, indent=2, ensure_ascii=False)
    print(f"Saved model to {output_dir / 'ppo_intent.pt'}")


if __name__ == "__main__":
    main()
