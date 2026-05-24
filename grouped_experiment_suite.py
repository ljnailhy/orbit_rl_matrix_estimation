import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from leo_pe.utils.training_plots import plot_algorithm_comparison, plot_training_curves


ROOT = Path(__file__).resolve().parent


ORBITS = {
    "LEO": {"mean_motion": 0.00113, "horizon_steps": 700, "initial_velocity_scale": 0.025},
    "MEO": {"mean_motion": 0.00053, "horizon_steps": 620, "initial_velocity_scale": 0.030},
    "GEO": {"mean_motion": 7.2921159e-5, "horizon_steps": 560, "initial_velocity_scale": 0.030},
}


NOISE_LEVELS = {
    "light": {"obs_position_noise_std": 5.0, "obs_velocity_noise_std": 0.0008},
    "normal": {"obs_position_noise_std": 15.0, "obs_velocity_noise_std": 0.0020},
    "strong": {"obs_position_noise_std": 40.0, "obs_velocity_noise_std": 0.0060},
}


@dataclass
class TaskSpec:
    group: str
    target: str
    algorithm: str
    orbit: str = "LEO"
    mode_switching: bool = False
    noise_level: str = "normal"
    seed: int = 101

    @property
    def task_name(self) -> str:
        suffix = "_switch" if self.mode_switching else ""
        if self.group == "04_orbit_generalization":
            return "%s_%s" % (self.target, self.orbit)
        if self.group == "03_noise_robustness":
            return "%s_%s_noise" % (self.target, self.noise_level)
        return "%s%s" % (self.target, suffix)

    @property
    def path(self) -> Path:
        return ROOT / "experiments" / self.group / self.task_name / self.algorithm

    @property
    def summary_path(self) -> Path:
        return ROOT / "experiments" / self.group / self.task_name / "00_task_summary"


def _common_env_args(spec: TaskSpec) -> List[str]:
    orbit = ORBITS[spec.orbit]
    noise = NOISE_LEVELS[spec.noise_level]
    args = [
        "--estimate-target", spec.target,
        "--mean-motion", str(orbit["mean_motion"]),
        "--horizon-steps", str(orbit["horizon_steps"]),
        "--initial-position-scale", "1800.0",
        "--initial-velocity-scale", str(orbit["initial_velocity_scale"]),
        "--initial-layout", "opposed",
        "--pursuer-initial-position", "3200.0", "-1800.0", "-300.0",
        "--evader-initial-position", "-900.0", "1300.0", "900.0",
        "--initial-position-jitter", "60.0",
        "--initial-closing-speed", "0.16",
        "--initial-tangential-speed", "0.04",
        "--intercept-radius", "120.0",
        "--max-accel-p", "0.18",
        "--max-accel-e", "0.18",
        "--identification-weight", "80.0",
        "--terminal-identification-multiplier", "0.4",
        "--fuel-weight", "0.004",
        "--evader-compensation-gain", "0.85",
        "--pursuer-guidance-gain", "1.05",
        "--pursuer-guidance-position-gain", "0.000016",
        "--pursuer-guidance-velocity-gain", "0.030",
        "--evader-far-activity", "0.0",
        "--evader-activation-distance", "1800.0",
        "--evader-activation-width", "350.0",
        "--evader-nominal-accel", "0.012",
        "--evader-escape-gain", "0.25",
        "--evader-escape-velocity-gain", "0.020",
        "--process-position-noise-std", "0.02",
        "--process-velocity-noise-std", "0.00001",
        "--obs-position-noise-std", str(noise["obs_position_noise_std"]),
        "--obs-velocity-noise-std", str(noise["obs_velocity_noise_std"]),
        "--mode-switch-distances", "1350.0", "620.0",
    ]
    if spec.mode_switching:
        args.append("--enable-mode-switching")
    return args


def fixed_matrix_specs() -> List[TaskSpec]:
    targets = ["R", "Q", "S", "RQ", "RS", "QS", "RQS"]
    specs: List[TaskSpec] = []
    seed = 200
    for target in targets:
        for algorithm in ("DQN", "PPO", "TD3"):
            specs.append(TaskSpec("01_fixed_matrix_prediction", target, algorithm, seed=seed))
            seed += 1
    return specs


def mode_switching_specs() -> List[TaskSpec]:
    targets = ["R", "Q", "S", "RQS"]
    specs: List[TaskSpec] = []
    seed = 320
    for target in targets:
        for algorithm in ("DQN", "PPO", "TD3"):
            specs.append(TaskSpec("02_mode_switching_prediction", target, algorithm, mode_switching=True, seed=seed))
            seed += 1
    return specs


def noise_specs() -> List[TaskSpec]:
    targets = ["R", "Q", "S", "RQS"]
    specs: List[TaskSpec] = []
    seed = 440
    for target in targets:
        for noise in ("light", "normal", "strong"):
            for algorithm in ("DQN", "PPO", "TD3"):
                specs.append(TaskSpec("03_noise_robustness", target, algorithm, noise_level=noise, seed=seed))
                seed += 1
    return specs


def orbit_specs() -> List[TaskSpec]:
    specs: List[TaskSpec] = []
    seed = 600
    for orbit in ("LEO", "MEO", "GEO"):
        for target in ("R", "RQS"):
            for algorithm in ("DQN", "PPO", "TD3"):
                specs.append(TaskSpec("04_orbit_generalization", target, algorithm, orbit=orbit, seed=seed))
                seed += 1
    return specs


def all_specs(tier: str) -> List[TaskSpec]:
    if tier == "smoke":
        return [
            TaskSpec("01_fixed_matrix_prediction", "R", "DQN", seed=201),
            TaskSpec("01_fixed_matrix_prediction", "R", "PPO", seed=202),
            TaskSpec("01_fixed_matrix_prediction", "R", "TD3", seed=203),
        ]
    if tier == "core":
        targets = ["R", "Q", "S", "RQS"]
        specs = []
        seed = 700
        for target in targets:
            for algorithm in ("DQN", "PPO", "TD3"):
                specs.append(TaskSpec("01_fixed_matrix_prediction", target, algorithm, seed=seed))
                seed += 1
        specs.extend(mode_switching_specs())
        return specs
    return fixed_matrix_specs() + mode_switching_specs() + noise_specs() + orbit_specs()


def run_command(cmd: List[str], dry_run: bool = False) -> None:
    print("\n[RUN] %s" % " ".join(str(x) for x in cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def clean_spec(spec: TaskSpec, include_training: bool) -> None:
    targets = [spec.path / "02_evaluation", spec.path / "03_visuals"]
    if include_training:
        targets.append(spec.path / "01_model_and_training")
    for path in targets:
        if path.exists():
            shutil.rmtree(path)


def train_eval_visualize(spec: TaskSpec, args: argparse.Namespace) -> None:
    train_dir = spec.path / "01_model_and_training"
    eval_dir = spec.path / "02_evaluation"
    visual_dir = spec.path / "03_visuals" / spec.algorithm.lower()
    if args.clean:
        clean_spec(spec, include_training=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / "experiment_manifest.json").write_text(json.dumps(asdict(spec), indent=2, ensure_ascii=False), encoding="utf-8")

    common = _common_env_args(spec)
    if spec.algorithm == "DQN":
        model = train_dir / "dqn_agent.pt"
        if not (args.skip_existing and model.exists()):
            run_command([
                sys.executable, "train_dqn.py",
                "--episodes", str(args.dqn_episodes),
                "--epsilon-start", "0.38",
                "--epsilon-end", "0.02",
                "--candidate-noise", "0.16",
                "--dqn-relative-error-weight", "700.0",
                "--seed", str(spec.seed),
                "--output-dir", str(train_dir),
            ] + common, dry_run=args.dry_run)
        run_command([sys.executable, "eval_dqn.py", "--model", str(model), "--episodes", str(args.eval_episodes),
                     "--seed", "123", "--output-dir", str(eval_dir)] + common, dry_run=args.dry_run)
        run_command([sys.executable, "test.py", "--mode", "dqn", "--model", str(model), "--episodes", "1",
                     "--seed", "456", "--output-dir", str(visual_dir), "--fps", "8",
                     "--no-show-animation", "--animation-view", "both"] + (["--no-animation"] if args.no_animations else []) + common,
                    dry_run=args.dry_run)
    elif spec.algorithm == "PPO":
        model = train_dir / "ppo_intent.pt"
        if not (args.skip_existing and model.exists()):
            run_command([sys.executable, "train.py", "--episodes", str(args.ppo_episodes),
                         "--steps-per-update", "768", "--seed", str(spec.seed),
                         "--output-dir", str(train_dir)] + common, dry_run=args.dry_run)
        run_command([sys.executable, "run_experiments.py", "--model", str(model), "--episodes", str(args.eval_episodes),
                     "--seed", "123", "--output-dir", str(eval_dir), "--rl-label", "ppo"] + common,
                    dry_run=args.dry_run)
        run_command([sys.executable, "test.py", "--mode", "ppo", "--model", str(model), "--episodes", "1",
                     "--seed", "456", "--output-dir", str(visual_dir), "--fps", "8",
                     "--no-show-animation", "--animation-view", "both"] + (["--no-animation"] if args.no_animations else []) + common,
                    dry_run=args.dry_run)
    elif spec.algorithm == "TD3":
        model = train_dir / "td3_agent.pt"
        if not (args.skip_existing and model.exists()):
            run_command([sys.executable, "train_td3.py", "--episodes", str(args.td3_episodes),
                         "--exploration-noise-start", "0.90", "--exploration-noise-end", "0.08",
                         "--td3-relative-error-weight", "700.0", "--seed", str(spec.seed),
                         "--output-dir", str(train_dir)] + common, dry_run=args.dry_run)
        run_command([sys.executable, "eval_td3.py", "--model", str(model), "--episodes", str(args.eval_episodes),
                     "--seed", "123", "--output-dir", str(eval_dir)] + common, dry_run=args.dry_run)
        run_command([sys.executable, "test.py", "--mode", "td3", "--model", str(model), "--episodes", "1",
                     "--seed", "456", "--output-dir", str(visual_dir), "--fps", "8",
                     "--no-show-animation", "--animation-view", "both"] + (["--no-animation"] if args.no_animations else []) + common,
                    dry_run=args.dry_run)
    else:
        raise ValueError("Unknown algorithm: %s" % spec.algorithm)

    if not args.dry_run:
        plot_training_curves(train_dir, eval_dir, title="%s %s %s" % (spec.algorithm, spec.task_name, spec.orbit))
        maybe_drop_poor_results(spec, args.max_relative_error)


def read_summary(spec: TaskSpec) -> Optional[Dict]:
    path = spec.path / "02_evaluation" / "comparison_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def own_label(spec: TaskSpec) -> str:
    return spec.algorithm.lower()


def maybe_drop_poor_results(spec: TaskSpec, max_relative_error: float) -> None:
    payload = read_summary(spec)
    if payload is None:
        return
    label = own_label(spec)
    chosen = None
    for item in payload.get("summaries", []):
        if item.get("mode") == label:
            chosen = item
            break
    if chosen is None:
        return
    rel_error = float(chosen.get("mean_relative_param_error", np.inf))
    success = float(chosen.get("intercept_success_rate", 0.0))
    if rel_error > max_relative_error or success < args_success_floor():
        note = {
            "deleted_reason": "poor_result",
            "algorithm": spec.algorithm,
            "mean_relative_param_error": rel_error,
            "intercept_success_rate": success,
            "threshold_relative_error": max_relative_error,
        }
        note_path = spec.path / "01_model_and_training" / "poor_result_note.json"
        note_path.write_text(json.dumps(note, indent=2, ensure_ascii=False), encoding="utf-8")
        clean_spec(spec, include_training=False)
        print("[DROP] removed poor result files for %s/%s: rel_error=%.4f success=%.3f" % (
            spec.task_name, spec.algorithm, rel_error, success
        ))


def args_success_floor() -> float:
    return 0.70


def task_key(spec: TaskSpec) -> Tuple[str, str]:
    return spec.group, spec.task_name


def collect_task_specs(specs: Iterable[TaskSpec]) -> Dict[Tuple[str, str], List[TaskSpec]]:
    grouped: Dict[Tuple[str, str], List[TaskSpec]] = {}
    for spec in specs:
        grouped.setdefault(task_key(spec), []).append(spec)
    return grouped


def _load_training_series(spec: TaskSpec) -> Optional[Dict]:
    path = spec.path / "01_model_and_training" / "train_log.json"
    if not path.exists():
        return None
    records = json.loads(path.read_text(encoding="utf-8"))
    x = [float(row.get("episode", idx + 1)) for idx, row in enumerate(records)]
    reward = [float(row.get("return", np.nan)) for row in records]
    rel_error = [float(row.get("relative_param_error", np.nan)) for row in records]
    if spec.algorithm == "DQN":
        loss = [float(row["loss"]) if row.get("loss") is not None else np.nan for row in records]
    elif spec.algorithm == "PPO":
        loss = [float(row["policy_loss"]) if row.get("policy_loss") is not None else np.nan for row in records]
    else:
        loss = [float(row["critic_loss"]) if row.get("critic_loss") is not None else np.nan for row in records]
    return {"label": spec.algorithm.lower(), "x": x, "reward": reward, "loss": loss, "relative_param_error": rel_error}


def plot_task_training_summary(series: List[Dict], save_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    if not series:
        return
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=False)
    for item in series:
        x = np.asarray(item["x"], dtype=float)
        axes[0].plot(x, np.asarray(item["reward"], dtype=float), linewidth=1.4, label=item["label"])
        axes[1].plot(x, np.asarray(item["loss"], dtype=float), linewidth=1.4, label=item["label"])
        axes[2].plot(x, np.asarray(item["relative_param_error"], dtype=float), linewidth=1.4, label=item["label"])
    axes[0].set_title("training return")
    axes[1].set_title("training loss")
    axes[2].set_title("relative parameter error")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        ax.set_xlabel("episode")
    fig.suptitle(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def generate_task_summaries(specs: Iterable[TaskSpec]) -> None:
    grouped = collect_task_specs(specs)
    for (_group, _task), task_specs in grouped.items():
        rows: Dict[str, Dict] = {}
        series = []
        summary_dir = task_specs[0].summary_path
        summary_dir.mkdir(parents=True, exist_ok=True)
        for spec in task_specs:
            item = _load_training_series(spec)
            if item is not None:
                series.append(item)
            payload = read_summary(spec)
            if payload is None:
                continue
            for row in payload.get("summaries", []):
                label = row.get("mode")
                if label in ("fixed", "zero", "svsf_proxy", "lms_inverse", "mle_grid") or label == spec.algorithm.lower():
                    merged = dict(row)
                    merged["label"] = label
                    merged["algorithm_source"] = spec.algorithm
                    rows[label] = merged
        ordered_labels = ["fixed", "dqn", "ppo", "td3", "lms_inverse", "mle_grid", "svsf_proxy", "zero"]
        ordered = [rows[label] for label in ordered_labels if label in rows]
        if ordered:
            plot_algorithm_comparison(ordered, summary_dir / "task_result_comparison.png", "%s result comparison" % _task)
            (summary_dir / "task_result_comparison.json").write_text(
                json.dumps({"task": _task, "summaries": ordered}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if series:
            plot_task_training_summary(series, summary_dir / "task_training_summary.png", "%s RL training comparison" % _task)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grouped RL matrix-estimation experiments.")
    parser.add_argument("--tier", choices=["smoke", "core", "full"], default="smoke")
    parser.add_argument("--only-group", nargs="*", default=None)
    parser.add_argument("--only-task", nargs="*", default=None)
    parser.add_argument("--only-algorithm", nargs="*", default=None, choices=["DQN", "PPO", "TD3"])
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-animations", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--max-experiments", type=int, default=None)
    parser.add_argument("--dqn-episodes", type=int, default=120)
    parser.add_argument("--ppo-episodes", type=int, default=90)
    parser.add_argument("--td3-episodes", type=int, default=140)
    parser.add_argument("--eval-episodes", type=int, default=24)
    parser.add_argument("--max-relative-error", type=float, default=0.35)
    args = parser.parse_args()

    specs = all_specs(args.tier)
    if args.only_group:
        allowed = set(args.only_group)
        specs = [spec for spec in specs if spec.group in allowed]
    if args.only_task:
        allowed = set(args.only_task)
        specs = [spec for spec in specs if spec.task_name in allowed or spec.target in allowed]
    if args.only_algorithm:
        allowed = set(args.only_algorithm)
        specs = [spec for spec in specs if spec.algorithm in allowed]
    if args.max_experiments is not None:
        specs = specs[:args.max_experiments]

    print("[INFO] selected grouped experiments:")
    for spec in specs:
        print("  - %s / %s / %s" % (spec.group, spec.task_name, spec.algorithm))

    if not args.compare_only:
        for spec in specs:
            train_eval_visualize(spec, args)

    if not args.dry_run:
        generate_task_summaries(specs)
        print("[OK] task-level training and result summaries were generated.")


if __name__ == "__main__":
    main()
