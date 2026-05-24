from pathlib import Path
from typing import Any, Dict, List, Optional
import json

import numpy as np


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _moving_average(values: List[float], window: int = 10) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    window = max(1, min(int(window), arr.size))
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(arr, kernel, mode="same")


def _plot_lines(records: List[Dict], x_key: str, series: List[tuple], title: str, save_path: Path) -> bool:
    import matplotlib.pyplot as plt

    if not records:
        return False
    x = np.asarray([row.get(x_key, idx + 1) for idx, row in enumerate(records)], dtype=float)
    fig, axes = plt.subplots(len(series), 1, figsize=(9, max(3.0, 2.6 * len(series))), sharex=True)
    axes = np.atleast_1d(axes)
    plotted = False
    for ax, (key, label, smooth) in zip(axes, series):
        vals = [np.nan if row.get(key, np.nan) is None else row.get(key, np.nan) for row in records]
        y = np.asarray(vals, dtype=float)
        if np.all(np.isnan(y)):
            ax.set_visible(False)
            continue
        ax.plot(x, y, linewidth=1.1, alpha=0.45, label=label)
        if smooth:
            ax.plot(x, _moving_average(y.tolist(), window=10), linewidth=2.0, label="%s MA10" % label)
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        plotted = True
    axes[-1].set_xlabel(x_key)
    fig.suptitle(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if plotted:
        fig.savefig(save_path, dpi=180)
    plt.close(fig)
    return plotted


def plot_training_curves(training_dir: Path, evaluation_dir: Path, title: Optional[str] = None) -> Dict[str, str]:
    """Create compact training-curve figures for DQN, PPO, or CEM logs."""
    training_dir = Path(training_dir)
    evaluation_dir = Path(evaluation_dir)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    dqn_log = training_dir / "train_log.json"
    if dqn_log.exists():
        records = _read_json(dqn_log)
        path = evaluation_dir / "training_curves.png"
        ok = _plot_lines(
            records,
            "episode",
            [
                ("return", "episode return", True),
                ("loss", "DQN loss", True),
                ("policy_loss", "PPO policy loss", True),
                ("value_loss", "PPO value loss", True),
                ("param_error", "mean parameter error", True),
                ("abs_r_e_error", "mean parameter error", True),
                ("param_mse_log", "log parameter MSE", True),
                ("distance", "terminal distance / m", True),
                ("intercepted", "intercepted", True),
                ("epsilon", "epsilon", False),
            ],
            title or "RL training curves",
            path,
        )
        if ok:
            saved["training_curves"] = str(path)
        detailed_path = evaluation_dir / "dqn_training_curves_detailed.png"
        ok = _plot_lines(
            records,
            "episode",
            [
                ("return", "learning return", True),
                ("env_return", "environment return", True),
                ("loss", "DQN loss", True),
                ("relative_param_error", "relative parameter error", True),
                ("param_error", "absolute parameter error", True),
                ("distance", "terminal distance / m", True),
                ("min_distance", "minimum distance / m", True),
                ("epsilon", "epsilon", False),
            ],
            title or "DQN detailed training curves",
            detailed_path,
        )
        if ok:
            saved["dqn_training_curves_detailed"] = str(detailed_path)

    cem_log = training_dir / "policy_search_log.json"
    if cem_log.exists():
        records = _read_json(cem_log)
        path = evaluation_dir / "training_curves.png"
        ok = _plot_lines(
            records,
            "iteration",
            [
                ("mean_return", "mean return", True),
                ("best_return", "best return", True),
                ("mean_selection_score", "mean selection score", True),
                ("elite_selection_score", "elite selection score", True),
            ],
            title or "CEM policy-search training curves",
            path,
        )
        if ok:
            saved["training_curves"] = str(path)

    return saved


def plot_algorithm_comparison(summaries: List[Dict], save_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    if not summaries:
        return
    labels = [item["label"] for item in summaries]
    metrics = [
        ("mean_relative_param_error", "relative parameter error"),
        ("mean_abs_param_error", "absolute parameter error"),
        ("mean_min_distance", "minimum distance / m"),
        ("mean_terminal_distance", "terminal distance / m"),
        ("intercept_success_rate", "intercept success rate"),
        ("mean_pursuer_fuel", "pursuer fuel proxy"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    colors = ["#2563eb", "#16a34a", "#f97316", "#7c3aed", "#0f766e", "#dc2626", "#475569"]
    for ax, (key, name) in zip(axes.reshape(-1), metrics):
        values = [float(item.get(key, np.nan)) for item in summaries]
        ax.plot(labels, values, marker="o", linewidth=2.0, color=colors[metrics.index((key, name)) % len(colors)])
        ax.set_title(name)
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", rotation=25)
        if key == "intercept_success_rate":
            ax.set_ylim(0, 1.05)
    fig.suptitle(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
