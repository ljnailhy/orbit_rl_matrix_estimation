import argparse
from pathlib import Path
import json
from typing import Dict, List, Optional, Union

import numpy as np

from leo_pe.env import PursuitEvasionEnv
from leo_pe.agents import DQNAgent, PPOAgent, TD3Agent
from leo_pe.utils.config import EnvConfig
from leo_pe.utils.metrics import summarize_episodes
from leo_pe.utils.visualization import (
    plot_relative_trajectory,
    animate_relative_trajectory,
    plot_local_satellite_tracks,
    animate_local_satellite_tracks,
    plot_episode_diagnostics,
    save_episode_metrics,
)


def parse_args():
    defaults = EnvConfig()
    parser = argparse.ArgumentParser(description="Evaluate policy and show simple matplotlib trajectory animation.")
    parser.add_argument("--model", type=str, default="experiments/01_DQN_R_LEO_main/01_model_and_training/dqn_agent.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--horizon-steps", type=int, default=defaults.horizon_steps)
    parser.add_argument("--mean-motion", type=float, default=defaults.mean_motion)
    parser.add_argument("--output-dir", type=str, default="experiments/01_DQN_R_LEO_main/03_visuals/dqn")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--dynamics-model", type=str, default=defaults.dynamics_model,
                        choices=["hcw", "double_integrator"])
    parser.add_argument("--scalar-r-e", action="store_true",
                        help="Use the paper-style scalar R_E = r_E I_3 instead of the default diagonal R_E.")
    parser.add_argument("--estimate-target", type=str, default=defaults.estimate_target,
                        choices=["R", "Q", "S", "RQ", "RS", "QS", "RQS"],
                        help="Which cost matrices are estimated by the RL policy.")
    parser.add_argument("--mode", type=str, default="fixed", choices=["fixed", "ppo", "dqn", "td3", "zero"],
                        help="fixed: use exact matrix parameters; ppo/dqn: use trained RL estimator; zero: zero-action baseline.")
    parser.add_argument("--no-model", action="store_true", help="Deprecated alias for --mode zero.")
    parser.add_argument("--no-animation", action="store_true", help="Only evaluate metrics; do not generate GIF animations.")
    parser.add_argument("--no-show-animation", action="store_true", help="Save GIF files but do not pop up a matplotlib animation window.")
    parser.add_argument("--animation-view", type=str, default="satellite", choices=["relative", "satellite", "both"],
                        help="Which matplotlib animation to show/save. satellite shows both pursuer and evader moving.")
    parser.add_argument("--altitude-m", type=float, default=500000.0,
                        help="Reference circular-orbit altitude for two-satellite ECI visualization.")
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


PolicyAgent = Union[PPOAgent, DQNAgent, TD3Agent]


def load_agent_or_none(model_path: str, mode: str) -> Optional[PolicyAgent]:
    if mode not in ("ppo", "dqn", "td3"):
        return None
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("RL model not found: %s. Train first, or run test.py --mode fixed." % model_path)
    if mode == "dqn":
        return DQNAgent.load(str(path))
    if mode == "td3":
        return TD3Agent.load(str(path))
    return PPOAgent.load(str(path))


def select_action(env: PursuitEvasionEnv, obs: np.ndarray, agent: Optional[PolicyAgent], mode: str) -> np.ndarray:
    if mode == "fixed":
        # Fixed mode: use the exact r_E corresponding to the fixed evader parameter.
        return env.fixed_intent_action()
    if mode == "zero":
        return env.zero_action()
    if mode == "dqn":
        action, _ = agent.act(obs, epsilon=0.0)
        return action
    if mode == "td3":
        return agent.act(obs, noise_std=0.0)
    action, _, _ = agent.act(obs, deterministic=True)
    return action


def run_episode(env: PursuitEvasionEnv, agent: Optional[PolicyAgent], mode: str) -> Dict:
    obs, reset_info = env.reset()
    states: List[np.ndarray] = [env.x.copy()]
    distances: List[float] = [float(np.linalg.norm(env.x[:3]))]
    pursuer_fuel: List[float] = [0.0]
    evader_fuel: List[float] = [0.0]
    final_info: Dict = {}

    while True:
        action = select_action(env, obs, agent, mode)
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
        "pursuer_trajectory": np.array(final_info.get("pursuer_trajectory", []), dtype=np.float64),
        "evader_trajectory": np.array(final_info.get("evader_trajectory", []), dtype=np.float64),
        "distances": np.array(distances, dtype=np.float64),
        "pursuer_fuel": np.array(pursuer_fuel, dtype=np.float64),
        "evader_fuel": np.array(evader_fuel, dtype=np.float64),
        "intercepted": bool(final_info.get("intercepted", False)),
        "terminal_distance": float(distances[-1]),
        "steps": int(len(states) - 1),
        "true_params": reset_info.get("true_params", None),
        "final_info": final_info,
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.no_model:
        args.mode = "zero"

    cfg = build_env_config(args)
    env = PursuitEvasionEnv(cfg, seed=args.seed)
    agent = load_agent_or_none(args.model, args.mode)
    print("[INFO] test mode = %s" % args.mode)

    final_infos = []
    first_result = None
    for ep in range(args.episodes):
        result = run_episode(env, agent, args.mode)
        final_infos.append(result["final_info"])
        if ep == 0:
            first_result = result

    summary = summarize_episodes(final_infos)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(output_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if first_result is not None:
        traj = first_result["trajectory"]
        plot_relative_trajectory(
            traj,
            str(output_dir / "relative_chase_ep1.png"),
            intercept_radius=cfg.intercept_radius,
            title="Zero-sum differential-game X_PE trajectory (%s mode)" % args.mode,
        )
        pursuer_traj = first_result.get("pursuer_trajectory")
        evader_traj = first_result.get("evader_trajectory")
        plot_local_satellite_tracks(
            pursuer_traj,
            evader_traj,
            str(output_dir / "satellite_trajectories_ep1.png"),
            title="Local LVLH two-satellite trajectories (%s mode)" % args.mode,
            evader_activity=first_result.get("final_info", {}).get("evader_activity_history"),
            mode_history=first_result.get("final_info", {}).get("mode_history"),
        )
        plot_episode_diagnostics(
            first_result,
            str(output_dir / "episode_diagnostics_ep1.png"),
            dt=cfg.dt,
            intercept_radius=cfg.intercept_radius,
        )
        save_episode_metrics(first_result, str(output_dir / "trajectory_ep1_metrics.json"), cfg.dt)

        if not args.no_animation:
            show_animation = not args.no_show_animation
            relative_gif = output_dir / "relative_chase_ep1.gif"
            satellite_gif = output_dir / "satellite_trajectories_ep1.gif"

            if args.animation_view in ("relative", "both"):
                animate_relative_trajectory(
                    traj,
                    str(relative_gif),
                    dt=cfg.dt,
                    intercept_radius=cfg.intercept_radius,
                    fps=args.fps,
                    show=show_animation,
                )
                print("[OK] matplotlib GIF saved: %s" % relative_gif)

            if args.animation_view in ("satellite", "both"):
                animate_local_satellite_tracks(
                    pursuer_traj,
                    evader_traj,
                    str(satellite_gif),
                    dt=cfg.dt,
                    fps=args.fps,
                    show=show_animation,
                )
                print("[OK] matplotlib GIF saved: %s" % satellite_gif)

            if show_animation:
                print("[INFO] Matplotlib animation window closed; GIF file has also been saved in %s" % output_dir)


if __name__ == "__main__":
    main()
