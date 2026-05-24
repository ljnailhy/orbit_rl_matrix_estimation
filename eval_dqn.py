import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from leo_pe.agents import DQNAgent
from leo_pe.env import PursuitEvasionEnv
from leo_pe.utils.config import EnvConfig
from leo_pe.utils.baselines import run_lms_inverse_episode, run_mle_grid_episode, run_svsf_proxy_episode
from leo_pe.utils.metrics import summarize_episodes
from run_experiments import plot_summary
from test import build_env_config, run_episode


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(description="Evaluate fixed, DQN, and zero hypotheses.")
    parser.add_argument("--model", type=str, default="experiments/01_DQN_R_LEO_main/01_model_and_training/dqn_agent.pt")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=str, default="experiments/01_DQN_R_LEO_main/02_evaluation")
    parser.add_argument("--modes", nargs="+", default=["fixed", "dqn", "lms_inverse", "mle_grid", "svsf_proxy", "zero"],
                        choices=["fixed", "dqn", "lms_inverse", "mle_grid", "svsf_proxy", "zero"])
    parser.add_argument("--svsf-gain", type=float, default=0.75)
    parser.add_argument("--svsf-boundary", type=float, default=0.35)
    parser.add_argument("--svsf-measurement-noise", type=float, default=0.04)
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


def run_dqn_episode(env: PursuitEvasionEnv, agent: DQNAgent) -> Dict:
    obs, reset_info = env.reset()
    states = [env.x.copy()]
    distances = [float(np.linalg.norm(env.x[:3]))]
    pursuer_fuel = [0.0]
    evader_fuel = [0.0]
    final_info = {}
    while True:
        action, _ = agent.act(obs, epsilon=0.0)
        obs, reward, terminated, truncated, info = env.step(action)
        states.append(env.x.copy())
        distances.append(float(info["distance"]))
        pursuer_fuel.append(float(info["pursuer_fuel"]))
        evader_fuel.append(float(info["evader_fuel"]))
        final_info = info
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


def evaluate(cfg: EnvConfig, mode: str, dqn_agent: Optional[DQNAgent], episodes: int, seed: int, args=None) -> Dict:
    env = PursuitEvasionEnv(cfg, seed=seed)
    rng = np.random.default_rng(seed + 717)
    infos: List[Dict] = []
    terminal_distances = []
    min_distances = []
    for _ in range(episodes):
        if mode == "dqn":
            result = run_dqn_episode(env, dqn_agent)
        elif mode == "svsf_proxy":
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
            result = run_episode(env, None, mode)
        infos.append(result["final_info"])
        terminal_distances.append(result["terminal_distance"])
        min_distances.append(float(np.min(result["distances"])))
    summary = summarize_episodes(infos)
    summary["mode"] = mode
    summary["std_terminal_distance"] = float(np.std(terminal_distances))
    summary["std_min_distance"] = float(np.std(min_distances))
    return summary


def main():
    args = parse_args()
    cfg = build_env_config(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    agent = DQNAgent.load(args.model)

    summaries = [evaluate(cfg, mode, agent if mode == "dqn" else None, args.episodes, args.seed, args=args)
                 for mode in args.modes]
    payload = {"env_config": asdict(cfg), "model": args.model, "episodes": args.episodes, "summaries": summaries}
    with open(output_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    plot_summary(summaries, output_dir / "comparison_bars.png")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("[OK] saved: %s" % (output_dir / "comparison_summary.json"))


if __name__ == "__main__":
    main()
