import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from leo_pe.agents import PPOAgent
from leo_pe.env import PursuitEvasionEnv
from leo_pe.utils.config import EnvConfig
from leo_pe.utils.baselines import run_lms_inverse_episode, run_mle_grid_episode, run_svsf_proxy_episode
from leo_pe.utils.metrics import summarize_episodes
from test import run_episode


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(description="Compare fixed-oracle, PPO-estimated, and baseline r_E controllers.")
    parser.add_argument("--model", type=str, default="experiments/02_CEM_R_LEO/01_model_and_training/ppo_intent.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=str, default="experiments/02_CEM_R_LEO/02_evaluation")
    parser.add_argument("--modes", nargs="+", default=["fixed", "ppo", "lms_inverse", "mle_grid", "svsf_proxy", "zero"],
                        choices=["fixed", "ppo", "lms_inverse", "mle_grid", "svsf_proxy", "zero"])
    parser.add_argument("--rl-label", type=str, default="ppo",
                        help="Display label for the PPO-format model, e.g. ppo or cem.")
    parser.add_argument("--svsf-gain", type=float, default=0.75)
    parser.add_argument("--svsf-boundary", type=float, default=0.35)
    parser.add_argument("--svsf-measurement-noise", type=float, default=0.04)
    parser.add_argument("--dynamics-model", type=str, default=defaults.dynamics_model,
                        choices=["hcw", "double_integrator"])
    parser.add_argument("--scalar-r-e", action="store_true",
                        help="Use the paper-style scalar R_E = r_E I_3 instead of the default diagonal R_E.")
    parser.add_argument("--estimate-target", type=str, default=defaults.estimate_target,
                        choices=["R", "Q", "S", "RQ", "RS", "QS", "RQS"])
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--horizon-steps", type=int, default=defaults.horizon_steps)
    parser.add_argument("--mean-motion", type=float, default=defaults.mean_motion)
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
        use_fixed_evader_type=True,
    )


def load_agent(model_path: str, mode: str) -> Optional[PPOAgent]:
    if mode != "ppo":
        return None
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("PPO model not found: %s" % model_path)
    return PPOAgent.load(str(path))


def evaluate_mode(cfg: EnvConfig, mode: str, model_path: str, episodes: int, seed: int, args=None) -> Dict:
    env = PursuitEvasionEnv(cfg, seed=seed)
    agent = load_agent(model_path, mode)
    rng = np.random.default_rng(seed + 919)
    final_infos: List[Dict] = []
    terminal_distances = []
    min_distances = []
    for _ in range(episodes):
        if mode == "svsf_proxy":
            result = run_svsf_proxy_episode(
                env,
                rng,
                gain=args.svsf_gain if args is not None else 0.75,
                boundary=args.svsf_boundary if args is not None else 0.35,
                measurement_noise=args.svsf_measurement_noise if args is not None else 0.04,
            )
        elif mode == "mle_grid":
            result = run_mle_grid_episode(env, rng)
        elif mode == "lms_inverse":
            result = run_lms_inverse_episode(env, rng)
        else:
            result = run_episode(env, agent, mode)
        final_infos.append(result["final_info"])
        terminal_distances.append(result["terminal_distance"])
        min_distances.append(float(np.min(result["distances"])))
    summary = summarize_episodes(final_infos)
    summary["mode"] = mode
    summary["std_terminal_distance"] = float(np.std(terminal_distances))
    summary["std_min_distance"] = float(np.std(min_distances))
    return summary


def plot_summary(summaries: List[Dict], save_path: Path) -> None:
    import matplotlib.pyplot as plt

    modes = [item["mode"] for item in summaries]
    metrics = [
        ("intercept_success_rate", "Intercept success rate"),
        ("mean_abs_param_error", "Mean matrix-parameter error"),
        ("mean_terminal_distance", "Terminal distance / m"),
        ("mean_pursuer_fuel", "Pursuer fuel proxy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    colors = ["#2563eb", "#16a34a", "#8b5cf6", "#f97316", "#0f766e", "#dc2626"]
    for ax, (key, title) in zip(axes.reshape(-1), metrics):
        values = [item[key] for item in summaries]
        ax.bar(modes, values, color=colors[:len(modes)])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if key == "intercept_success_rate":
            ax.set_ylim(0, 1)
        for idx, value in enumerate(values):
            if key == "intercept_success_rate":
                label = "%.2f" % value
            elif value >= 1000:
                label = "%.1e" % value
            else:
                label = "%.2f" % value
            ax.text(idx, value, label, ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    cfg = build_env_config(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for mode in args.modes:
        summary = evaluate_mode(cfg, mode, args.model, args.episodes, args.seed, args=args)
        if mode == "ppo":
            summary["mode"] = args.rl_label
        summaries.append(summary)
        print("[%s] %s" % (mode, json.dumps(summary, ensure_ascii=False)))

    payload = {
        "env_config": asdict(cfg),
        "model": args.model,
        "episodes": args.episodes,
        "seed": args.seed,
        "summaries": summaries,
    }
    with open(output_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    plot_summary(summaries, output_dir / "comparison_bars.png")

    print("[OK] saved: %s" % (output_dir / "comparison_summary.json"))
    print("[OK] saved: %s" % (output_dir / "comparison_bars.png"))


if __name__ == "__main__":
    main()
