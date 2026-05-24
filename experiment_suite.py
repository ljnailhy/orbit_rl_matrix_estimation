import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from leo_pe.utils.training_plots import plot_algorithm_comparison, plot_training_curves


ROOT = Path(__file__).resolve().parent

ORBITS = {
    "LEO": {
        "mean_motion": 0.00113,
        "initial_position_scale": 1800.0,
        "initial_velocity_scale": 0.025,
        "horizon_steps": 700,
    },
    "GEO": {
        "mean_motion": 7.2921159e-5,
        "initial_position_scale": 2600.0,
        "initial_velocity_scale": 0.030,
        "horizon_steps": 420,
    },
    "MEO": {
        "mean_motion": 0.00053,
        "initial_position_scale": 2200.0,
        "initial_velocity_scale": 0.040,
        "horizon_steps": 390,
    },
}


@dataclass
class ExperimentSpec:
    name: str
    algorithm: str
    estimate_target: str
    orbit: str
    mode_switching: bool = False
    seed: int = 37

    @property
    def path(self) -> Path:
        return ROOT / "experiments" / self.name


def _common_env_args(spec: ExperimentSpec) -> List[str]:
    orbit = ORBITS[spec.orbit]
    args = [
        "--estimate-target", spec.estimate_target,
        "--mean-motion", str(orbit["mean_motion"]),
        "--horizon-steps", str(orbit["horizon_steps"]),
        "--initial-position-scale", str(orbit["initial_position_scale"]),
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
        "--obs-position-noise-std", "15.0",
        "--obs-velocity-noise-std", "0.002",
        "--mode-switch-distances", "1350.0", "620.0",
    ]
    if spec.mode_switching:
        args.append("--enable-mode-switching")
    return args


def representative_specs() -> List[ExperimentSpec]:
    return [
        ExperimentSpec("01_DQN_R_LEO_main", "DQN", "R", "LEO", False, 37),
        ExperimentSpec("02_CEM_R_LEO", "CEM", "R", "LEO", False, 33),
        ExperimentSpec("03_DQN_RQ_LEO", "DQN", "RQ", "LEO", False, 43),
        ExperimentSpec("05_DQN_Q_LEO", "DQN", "Q", "LEO", False, 45),
        ExperimentSpec("06_DQN_S_LEO", "DQN", "S", "LEO", False, 46),
        ExperimentSpec("07_DQN_RS_LEO", "DQN", "RS", "LEO", False, 47),
        ExperimentSpec("08_DQN_QS_LEO", "DQN", "QS", "LEO", False, 48),
        ExperimentSpec("09_DQN_RQS_LEO", "DQN", "RQS", "LEO", False, 49),
        ExperimentSpec("10_DQN_R_GEO", "DQN", "R", "GEO", False, 50),
        ExperimentSpec("16_DQN_RQS_GEO", "DQN", "RQS", "GEO", False, 56),
        ExperimentSpec("17_DQN_R_LEO_SWITCH", "DQN", "R", "LEO", True, 57),
        ExperimentSpec("23_DQN_RQS_LEO_SWITCH", "DQN", "RQS", "LEO", True, 63),
        ExperimentSpec("31_PPO_R_LEO", "PPO", "R", "LEO", False, 71),
        ExperimentSpec("34_CEM_RQS_LEO", "CEM", "RQS", "LEO", False, 74),
    ]


def full_specs() -> List[ExperimentSpec]:
    specs: List[ExperimentSpec] = [
        ExperimentSpec("01_DQN_R_LEO_main", "DQN", "R", "LEO", False, 37),
        ExperimentSpec("02_CEM_R_LEO", "CEM", "R", "LEO", False, 33),
        ExperimentSpec("03_DQN_RQ_LEO", "DQN", "RQ", "LEO", False, 43),
        ExperimentSpec("04_DQN_R_MEO_like", "DQN", "R", "MEO", False, 53),
    ]
    matrix_targets = ["Q", "S", "RS", "QS", "RQS"]
    for idx, target in enumerate(matrix_targets, start=5):
        specs.append(ExperimentSpec("%02d_DQN_%s_LEO" % (idx, target), "DQN", target, "LEO", False, 40 + idx))
    geo_names = ["R", "Q", "S", "RQ", "RS", "QS", "RQS"]
    for offset, target in enumerate(geo_names, start=10):
        specs.append(ExperimentSpec("%02d_DQN_%s_GEO" % (offset, target), "DQN", target, "GEO", False, 40 + offset))
    for offset, target in enumerate(geo_names, start=17):
        specs.append(ExperimentSpec("%02d_DQN_%s_LEO_SWITCH" % (offset, target), "DQN", target, "LEO", True, 40 + offset))
    for offset, target in enumerate(geo_names, start=24):
        specs.append(ExperimentSpec("%02d_DQN_%s_GEO_SWITCH" % (offset, target), "DQN", target, "GEO", True, 40 + offset))
    specs.extend(
        [
            ExperimentSpec("31_PPO_R_LEO", "PPO", "R", "LEO", False, 71),
            ExperimentSpec("32_PPO_RQS_LEO", "PPO", "RQS", "LEO", False, 72),
            ExperimentSpec("33_PPO_R_GEO", "PPO", "R", "GEO", False, 73),
            ExperimentSpec("34_CEM_RQS_LEO", "CEM", "RQS", "LEO", False, 74),
            ExperimentSpec("35_CEM_R_GEO", "CEM", "R", "GEO", False, 75),
        ]
    )
    return specs


def select_specs(tier: str) -> List[ExperimentSpec]:
    return full_specs() if tier == "full" else representative_specs()


def run_command(cmd: List[str], dry_run: bool = False) -> None:
    print("\n[RUN] %s" % " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def clean_result_dirs(spec: ExperimentSpec, include_training: bool = False) -> None:
    targets = [spec.path / "02_evaluation", spec.path / "03_visuals"]
    if include_training:
        targets.append(spec.path / "01_model_and_training")
    for path in targets:
        if path.exists():
            shutil.rmtree(path)


def train_and_evaluate(
    spec: ExperimentSpec,
    args: argparse.Namespace,
    dqn_episodes: int,
    ppo_episodes: int,
    cem_iterations: int,
    cem_population: int,
    eval_episodes: int,
) -> None:
    train_dir = spec.path / "01_model_and_training"
    eval_dir = spec.path / "02_evaluation"
    visual_dir = spec.path / "03_visuals" / spec.algorithm.lower()
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    common = _common_env_args(spec)

    if args.clean:
        clean_result_dirs(spec, include_training=True)
        train_dir.mkdir(parents=True, exist_ok=True)
        eval_dir.mkdir(parents=True, exist_ok=True)
        visual_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = train_dir / "experiment_manifest.json"
    metadata_path.write_text(json.dumps(asdict(spec), indent=2, ensure_ascii=False), encoding="utf-8")

    if spec.algorithm == "DQN":
        model = train_dir / "dqn_agent.pt"
        if not (args.skip_existing and model.exists()):
            run_command(
                [
                    sys.executable, "train_dqn.py",
                    "--episodes", str(dqn_episodes),
                    "--epsilon-start", "0.38",
                    "--epsilon-end", "0.02",
                    "--candidate-noise", "0.16",
                    "--dqn-relative-error-weight", "700.0",
                    "--seed", str(spec.seed),
                    "--output-dir", str(train_dir),
                ] + common,
                dry_run=args.dry_run,
            )
        run_command(
            [
                sys.executable, "eval_dqn.py",
                "--model", str(model),
                "--episodes", str(eval_episodes),
                "--seed", "123",
                "--output-dir", str(eval_dir),
            ] + common,
            dry_run=args.dry_run,
        )
        run_command(
            [
                sys.executable, "test.py",
                "--mode", "dqn",
                "--model", str(model),
                "--episodes", "1",
                "--seed", "456",
                "--output-dir", str(visual_dir),
                "--fps", "8",
                "--no-show-animation",
                "--animation-view", "both",
            ] + (["--no-animation"] if args.no_animations else []) + common,
            dry_run=args.dry_run,
        )
    elif spec.algorithm == "PPO":
        model = train_dir / "ppo_intent.pt"
        if not (args.skip_existing and model.exists()):
            run_command(
                [
                    sys.executable, "train.py",
                    "--episodes", str(ppo_episodes),
                    "--steps-per-update", "768",
                    "--seed", str(spec.seed),
                    "--output-dir", str(train_dir),
                ] + common,
                dry_run=args.dry_run,
            )
        run_command(
            [
                sys.executable, "run_experiments.py",
                "--model", str(model),
                "--episodes", str(eval_episodes),
                "--seed", "123",
                "--output-dir", str(eval_dir),
                "--rl-label", "ppo",
            ] + common,
            dry_run=args.dry_run,
        )
        run_command(
            [
                sys.executable, "test.py",
                "--mode", "ppo",
                "--model", str(model),
                "--episodes", "1",
                "--seed", "456",
                "--output-dir", str(visual_dir),
                "--fps", "8",
                "--no-show-animation",
                "--animation-view", "both",
            ] + (["--no-animation"] if args.no_animations else []) + common,
            dry_run=args.dry_run,
        )
    elif spec.algorithm == "CEM":
        model = train_dir / "ppo_intent.pt"
        if not (args.skip_existing and model.exists()):
            run_command(
                [
                    sys.executable, "train_policy_search.py",
                    "--iterations", str(cem_iterations),
                    "--population", str(cem_population),
                    "--episodes-per-candidate", "1",
                    "--selection-relative-weight", "10000",
                    "--seed", str(spec.seed),
                    "--output-dir", str(train_dir),
                ] + common,
                dry_run=args.dry_run,
            )
        run_command(
            [
                sys.executable, "run_experiments.py",
                "--model", str(model),
                "--episodes", str(eval_episodes),
                "--seed", "123",
                "--output-dir", str(eval_dir),
                "--rl-label", "cem",
            ] + common,
            dry_run=args.dry_run,
        )
        run_command(
            [
                sys.executable, "test.py",
                "--mode", "ppo",
                "--model", str(model),
                "--episodes", "1",
                "--seed", "456",
                "--output-dir", str(visual_dir),
                "--fps", "8",
                "--no-show-animation",
                "--animation-view", "both",
            ] + (["--no-animation"] if args.no_animations else []) + common,
            dry_run=args.dry_run,
        )
    else:
        raise ValueError("Unknown algorithm: %s" % spec.algorithm)

    if not args.dry_run:
        plot_training_curves(train_dir, eval_dir, title="%s %s %s%s" % (
            spec.algorithm,
            spec.estimate_target,
            spec.orbit,
            " mode-switch" if spec.mode_switching else "",
        ))
        maybe_delete_poor_results(spec, args.max_relative_error)


def read_comparison_summary(spec: ExperimentSpec) -> Optional[Dict]:
    path = spec.path / "02_evaluation" / "comparison_summary.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload


def target_algorithm_label(spec: ExperimentSpec) -> str:
    return spec.algorithm.lower()


def maybe_delete_poor_results(spec: ExperimentSpec, max_relative_error: float) -> None:
    payload = read_comparison_summary(spec)
    if payload is None:
        return
    mode_name = target_algorithm_label(spec)
    summaries = payload.get("summaries", [])
    chosen = None
    for item in summaries:
        if item.get("mode") == mode_name:
            chosen = item
            break
    if chosen is None:
        return
    rel_error = float(chosen.get("mean_relative_param_error", np.inf))
    success = float(chosen.get("intercept_success_rate", 0.0))
    if rel_error > max_relative_error:
        quality_note = {
            "deleted_reason": "poor_result",
            "mean_relative_param_error": rel_error,
            "intercept_success_rate": success,
            "threshold_relative_error": max_relative_error,
        }
        train_note = spec.path / "01_model_and_training" / "poor_result_note.json"
        train_note.write_text(json.dumps(quality_note, indent=2, ensure_ascii=False), encoding="utf-8")
        clean_result_dirs(spec, include_training=False)
        print("[DROP] removed poor result files for %s: rel_error=%.4f success=%.3f" % (spec.name, rel_error, success))


def generate_unified_comparisons(specs: Iterable[ExperimentSpec]) -> None:
    groups: Dict[tuple, List[Dict]] = {}
    group_specs: Dict[tuple, List[ExperimentSpec]] = {}
    for spec in specs:
        payload = read_comparison_summary(spec)
        if payload is None:
            continue
        key = (spec.estimate_target, spec.orbit, spec.mode_switching)
        group_specs.setdefault(key, []).append(spec)
        for item in payload.get("summaries", []):
            label = item.get("mode", spec.algorithm.lower())
            if label in ("fixed", "zero", "svsf_proxy") or label == spec.algorithm.lower():
                row = dict(item)
                row["label"] = label
                row["experiment"] = spec.name
                groups.setdefault(key, []).append(row)

    for key, rows in groups.items():
        dedup: Dict[str, Dict] = {}
        for row in rows:
            dedup[row["label"]] = row
        ordered_labels = ["fixed", "dqn", "ppo", "cem", "lms_inverse", "mle_grid", "svsf_proxy", "zero"]
        ordered = [dedup[label] for label in ordered_labels if label in dedup]
        if len(ordered) < 2:
            continue
        target, orbit, switching = key
        title = "%s %s%s: unified algorithm comparison" % (orbit, target, " mode-switch" if switching else "")
        for spec in group_specs.get(key, []):
            eval_dir = spec.path / "02_evaluation"
            if not eval_dir.exists():
                continue
            plot_algorithm_comparison(ordered, eval_dir / "unified_algorithm_comparison.png", title)
            (eval_dir / "unified_algorithm_comparison.json").write_text(
                json.dumps({"group": {"target": target, "orbit": orbit, "mode_switching": switching}, "summaries": ordered},
                           indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


def _load_training_series(spec: ExperimentSpec) -> Optional[Dict]:
    train_dir = spec.path / "01_model_and_training"
    if spec.algorithm in ("DQN", "PPO"):
        path = train_dir / "train_log.json"
        if not path.exists():
            return None
        records = json.loads(path.read_text(encoding="utf-8"))
        x = [float(row.get("episode", idx + 1)) for idx, row in enumerate(records)]
        reward = [float(row.get("return", np.nan)) for row in records]
        if spec.algorithm == "DQN":
            loss = [float(row["loss"]) if row.get("loss") is not None else np.nan for row in records]
        else:
            loss = [float(row["policy_loss"]) if row.get("policy_loss") is not None else np.nan for row in records]
        return {"label": spec.algorithm.lower(), "x": x, "reward": reward, "loss": loss}
    if spec.algorithm == "CEM":
        path = train_dir / "policy_search_log.json"
        if not path.exists():
            return None
        records = json.loads(path.read_text(encoding="utf-8"))
        x = [float(row.get("iteration", idx + 1)) for idx, row in enumerate(records)]
        reward = [float(row.get("best_return", row.get("mean_return", np.nan))) for row in records]
        loss = [-float(row.get("elite_selection_score", row.get("best_selection_score", np.nan))) for row in records]
        return {"label": "cem", "x": x, "reward": reward, "loss": loss}
    return None


def _plot_unified_training_curves(series: List[Dict], save_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    if not series:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    for item in series:
        x = np.asarray(item["x"], dtype=float)
        reward = np.asarray(item["reward"], dtype=float)
        loss = np.asarray(item["loss"], dtype=float)
        axes[0].plot(x, reward, linewidth=1.4, label=item["label"])
        if not np.all(np.isnan(loss)):
            axes[1].plot(x, loss, linewidth=1.4, label=item["label"])
    axes[0].set_title("training reward / return")
    axes[1].set_title("training loss or optimization-loss proxy")
    for ax in axes:
        ax.set_xlabel("episode / iteration")
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def generate_unified_training_comparisons(specs: Iterable[ExperimentSpec]) -> None:
    groups: Dict[tuple, List[ExperimentSpec]] = {}
    for spec in specs:
        groups.setdefault((spec.estimate_target, spec.orbit, spec.mode_switching), []).append(spec)
    for key, group_specs in groups.items():
        series = []
        for spec in group_specs:
            item = _load_training_series(spec)
            if item is not None:
                series.append(item)
        if len(series) < 2:
            continue
        target, orbit, switching = key
        title = "%s %s%s: unified training curves" % (orbit, target, " mode-switch" if switching else "")
        for spec in group_specs:
            eval_dir = spec.path / "02_evaluation"
            if eval_dir.exists():
                _plot_unified_training_curves(series, eval_dir / "unified_training_curves.png", title)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run organized one-to-one orbital pursuit-evasion RL matrix experiments.")
    parser.add_argument("--tier", choices=["representative", "full"], default="representative")
    parser.add_argument("--quick", action="store_true", help="Use shorter runs for a fast pass.")
    parser.add_argument("--only", nargs="*", default=None, help="Run only experiments whose folder names are listed.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse trained models if the model file already exists.")
    parser.add_argument("--clean", action="store_true", help="Remove old model/result files for selected experiments before running.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-animations", action="store_true", help="Skip GIF creation but still save static plots and metrics.")
    parser.add_argument("--max-experiments", type=int, default=None)
    parser.add_argument("--compare-only", action="store_true",
                        help="Only regenerate unified evaluation/training comparison plots from existing results.")
    parser.add_argument("--max-relative-error", type=float, default=0.18,
                        help="Delete evaluation/visual result files if the RL estimator is worse than this.")
    args = parser.parse_args()

    specs = select_specs(args.tier)
    if args.only:
        names = set(args.only)
        specs = [spec for spec in specs if spec.name in names]
    if args.max_experiments is not None:
        specs = specs[:args.max_experiments]

    dqn_episodes = 120 if args.quick else 320
    ppo_episodes = 90 if args.quick else 260
    cem_iterations = 18 if args.quick else 40
    cem_population = 24 if args.quick else 42
    eval_episodes = 24 if args.quick else 80

    print("[INFO] selected experiments:")
    for spec in specs:
        print("  - %s (%s, target=%s, orbit=%s, switch=%s)" % (
            spec.name, spec.algorithm, spec.estimate_target, spec.orbit, spec.mode_switching
        ))

    if not args.compare_only:
        for spec in specs:
            train_and_evaluate(spec, args, dqn_episodes, ppo_episodes, cem_iterations, cem_population, eval_episodes)

    if not args.dry_run:
        generate_unified_comparisons(specs)
        generate_unified_training_comparisons(specs)
        print("[OK] unified comparison plots were written into each matching experiment's 02_evaluation folder.")


if __name__ == "__main__":
    main()
