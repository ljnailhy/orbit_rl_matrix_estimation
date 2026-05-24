from pathlib import Path
from typing import Optional, Tuple
import json
import numpy as np


def axis_limits(points: np.ndarray, min_span: float = 50.0, margin_fraction: float = 0.08) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    pts = np.asarray(points, dtype=np.float64)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(np.max(maxs - mins))
    span = max(span, min_span)
    half = 0.5 * span * (1.0 + 2.0 * float(margin_fraction))
    return (center[0] - half, center[0] + half), (center[1] - half, center[1] + half), (center[2] - half, center[2] + half)


def set_3d_limits(ax, xlim, ylim, zlim) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def fixed_km_window(half_extent: float = 4.0) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    half = float(half_extent)
    return (-half, half), (-half, half), (-half, half)


def co_moving_positions(pursuer: np.ndarray, evader: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    center = 0.5 * (pursuer + evader)
    return pursuer - center, evader - center


def drift_removed_positions(pursuer: np.ndarray, evader: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    center = 0.5 * (pursuer + evader)
    if len(center) < 2:
        return pursuer - center, evader - center
    tau = np.linspace(-1.0, 1.0, len(center))
    reference = np.zeros_like(center)
    for axis in range(3):
        coeff = np.polyfit(tau, center[:, axis], deg=1)
        reference[:, axis] = np.polyval(coeff, tau)
    return pursuer - reference, evader - reference


def target_drift_removed_positions(pursuer: np.ndarray, evader: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(evader) < 2:
        return pursuer - evader, evader - evader
    tau = np.linspace(-1.0, 1.0, len(evader))
    degree = min(2, len(evader) - 1)
    reference = np.zeros_like(evader)
    for axis in range(3):
        coeff = np.polyfit(tau, evader[:, axis], deg=degree)
        reference[:, axis] = np.polyval(coeff, tau)
    return pursuer - reference, evader - reference


def add_direction_arrows(ax, points: np.ndarray, color: str, count: int = 3) -> None:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        return
    arrow_len = 0.075 * max(float(np.max(np.ptp(pts, axis=0))), 1.0)
    indices = np.linspace(max(1, len(pts) // 6), len(pts) - 3, count, dtype=int)
    for idx in indices:
        start = pts[idx]
        delta = pts[idx + 2] - pts[idx]
        norm = float(np.linalg.norm(delta))
        if norm <= 1e-9:
            continue
        ax.quiver(
            start[0], start[1], start[2],
            delta[0], delta[1], delta[2],
            length=arrow_len,
            normalize=True,
            color=color,
            linewidth=1.0,
            arrow_length_ratio=0.35,
        )


def split_symmetric_pair(relative_traj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback only: use +/-0.5 X_PE if absolute X_P/X_E are not supplied."""
    rel = np.asarray(relative_traj, dtype=np.float64)[:, :3]
    return 0.5 * rel, -0.5 * rel


def plot_relative_trajectory(relative_traj: np.ndarray, save_path: str, intercept_radius: float = 20.0,
                             title: str = "Relative X_PE trajectory") -> None:
    import matplotlib.pyplot as plt

    traj = np.asarray(relative_traj, dtype=np.float64)
    pos_m = traj[:, :3]
    pos = pos_m / 1000.0
    distances = np.linalg.norm(pos_m, axis=1) / 1000.0
    points = np.vstack([pos, np.zeros((1, 3), dtype=np.float64)])
    xlim, ylim, zlim = axis_limits(points, min_span=max(1.0, min(8.0, float(distances[0]))))

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], linewidth=2.0, label="X_PE = X_P - X_E")
    ax.scatter([0.0], [0.0], [0.0], marker="^", s=80, label="target/origin")
    ax.scatter([pos[0, 0]], [pos[0, 1]], [pos[0, 2]], marker="o", s=45, label="start")
    ax.scatter([pos[-1, 0]], [pos[-1, 1]], [pos[-1, 2]], marker="x", s=70, label="end")

    u = np.linspace(0, 2.0 * np.pi, 24)
    v = np.linspace(0, np.pi, 12)
    radius_km = intercept_radius / 1000.0
    xs = radius_km * np.outer(np.cos(u), np.sin(v))
    ys = radius_km * np.outer(np.sin(u), np.sin(v))
    zs = radius_km * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, linewidth=0.35, alpha=0.3)

    ax.set_title("%s\ninitial=%.2f km, final=%.2f km, min=%.2f km" % (title, distances[0], distances[-1], distances.min()))
    ax.set_xlabel("x radial / km")
    ax.set_ylabel("y along-track / km")
    ax.set_zlabel("z cross-track / km")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=180)
    plt.close(fig)


def plot_local_satellite_tracks(pursuer_states: np.ndarray, evader_states: np.ndarray, save_path: str,
                                title: str = "Local LVLH two-satellite trajectories",
                                view_mode: str = "target_drift_removed",
                                evader_activity: Optional[np.ndarray] = None,
                                mode_history: Optional[np.ndarray] = None) -> None:
    import matplotlib.pyplot as plt

    pursuer = np.asarray(pursuer_states, dtype=np.float64)[:, :3]
    evader = np.asarray(evader_states, dtype=np.float64)[:, :3]
    if view_mode == "target_drift_removed":
        plot_pursuer, plot_evader = target_drift_removed_positions(pursuer, evader)
        title = "%s (encounter-frame view)" % title
    elif view_mode == "drift_removed":
        plot_pursuer, plot_evader = drift_removed_positions(pursuer, evader)
        title = "%s (drift-removed view)" % title
    elif view_mode == "comoving":
        plot_pursuer, plot_evader = co_moving_positions(pursuer, evader)
        title = "%s (co-moving view)" % title
    elif view_mode == "raw":
        plot_pursuer, plot_evader = pursuer, evader
        title = "%s (local LVLH frame)" % title
    else:
        plot_pursuer, plot_evader = pursuer, evader
    rel = pursuer - evader
    distances = np.linalg.norm(rel, axis=1) / 1000.0
    plot_pursuer = plot_pursuer / 1000.0
    plot_evader = plot_evader / 1000.0
    if view_mode == "target_drift_removed":
        xlim, ylim, zlim = fixed_km_window(4.0)
    else:
        xlim, ylim, zlim = axis_limits(
            np.vstack([plot_pursuer, plot_evader]),
            min_span=max(1.0, min(8.0, float(distances[0]))),
        )

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(plot_pursuer[:, 0], plot_pursuer[:, 1], plot_pursuer[:, 2], linewidth=2.0, label="pursuer track")
    ax.plot(plot_evader[:, 0], plot_evader[:, 1], plot_evader[:, 2], linewidth=2.0, label="evader track")
    add_direction_arrows(ax, plot_pursuer, "tab:blue")
    add_direction_arrows(ax, plot_evader, "tab:orange")
    ax.scatter([plot_pursuer[0, 0]], [plot_pursuer[0, 1]], [plot_pursuer[0, 2]], marker="^", s=65, label="pursuer start")
    ax.scatter([plot_evader[0, 0]], [plot_evader[0, 1]], [plot_evader[0, 2]], marker="s", s=55, label="evader start")
    if evader_activity is not None:
        activity = np.asarray(evader_activity, dtype=np.float64).reshape(-1)
        if activity.size and np.any(activity > 0.5):
            alert_idx = min(int(np.argmax(activity > 0.5)), len(plot_evader) - 1)
            ax.scatter(
                [plot_evader[alert_idx, 0]],
                [plot_evader[alert_idx, 1]],
                [plot_evader[alert_idx, 2]],
                marker="D",
                s=52,
                color="tab:orange",
                edgecolors="k",
                linewidths=0.4,
                label="evader alert",
            )
    if mode_history is not None:
        modes = np.asarray(mode_history, dtype=int).reshape(-1)
        switches = np.where(np.diff(modes) != 0)[0] + 1 if modes.size > 1 else np.array([], dtype=int)
        for idx, switch_idx in enumerate(switches[:4]):
            switch_idx = min(int(switch_idx), len(plot_evader) - 1)
            label = "mode switch" if idx == 0 else None
            ax.scatter(
                [plot_evader[switch_idx, 0]],
                [plot_evader[switch_idx, 1]],
                [plot_evader[switch_idx, 2]],
                marker="*",
                s=90,
                color="tab:red",
                edgecolors="k",
                linewidths=0.4,
                label=label,
            )
            ax.text(
                plot_evader[switch_idx, 0],
                plot_evader[switch_idx, 1],
                plot_evader[switch_idx, 2],
                "%d->%d" % (modes[switch_idx - 1], modes[switch_idx]),
                fontsize=8,
            )
    ax.scatter([plot_pursuer[-1, 0]], [plot_pursuer[-1, 1]], [plot_pursuer[-1, 2]], marker="x", s=70, label="pursuer end")
    ax.scatter([plot_evader[-1, 0]], [plot_evader[-1, 1]], [plot_evader[-1, 2]], marker="x", s=70, label="evader end")
    ax.plot([plot_pursuer[-1, 0], plot_evader[-1, 0]], [plot_pursuer[-1, 1], plot_evader[-1, 1]], [plot_pursuer[-1, 2], plot_evader[-1, 2]], linestyle="--", linewidth=1.0, label="final separation")
    ax.set_title("%s\ninitial=%.2f km, final=%.2f km, min=%.2f km" % (title, distances[0], distances[-1], distances.min()))
    ax.set_xlabel("local x / km")
    ax.set_ylabel("local y / km")
    ax.set_zlabel("local z / km")
    set_3d_limits(ax, xlim, ylim, zlim)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=180)
    plt.close(fig)


def plot_episode_diagnostics(result: dict, save_path: str, dt: float, intercept_radius: float) -> None:
    import matplotlib.pyplot as plt

    distances = np.asarray(result["distances"], dtype=np.float64)
    rel_states = np.asarray(result["trajectory"], dtype=np.float64)
    pursuer_fuel = np.asarray(result["pursuer_fuel"], dtype=np.float64)
    evader_fuel = np.asarray(result["evader_fuel"], dtype=np.float64)
    final_info = result.get("final_info", {})
    pursuer_controls = np.asarray(final_info.get("pursuer_controls", []), dtype=np.float64)
    evader_controls = np.asarray(final_info.get("evader_controls", []), dtype=np.float64)
    evader_activity = np.asarray(final_info.get("evader_activity_history", []), dtype=np.float64)
    mode_history = np.asarray(final_info.get("mode_history", []), dtype=np.int64)
    activation_distance = final_info.get("evader_activation_distance")

    t = np.arange(len(distances), dtype=np.float64) * float(dt)
    speed = np.linalg.norm(rel_states[:, 3:6], axis=1)
    ctrl_t = np.arange(len(pursuer_controls), dtype=np.float64) * float(dt)
    u_p_norm = np.linalg.norm(pursuer_controls, axis=1) if pursuer_controls.size else np.array([])
    u_e_norm = np.linalg.norm(evader_controls, axis=1) if evader_controls.size else np.array([])

    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=False)
    axes[0].plot(t, distances, linewidth=1.8, label="separation")
    axes[0].axhline(intercept_radius, color="tab:red", linestyle="--", linewidth=1.0, label="capture radius")
    if activation_distance is not None:
        axes[0].axhline(float(activation_distance), color="tab:green", linestyle=":", linewidth=1.2, label="evader alert distance")
    axes[0].set_ylabel("distance / m")
    axes[0].set_title("Episode diagnostics: initial %.1f m, final %.1f m" % (distances[0], distances[-1]))
    axes[0].legend(loc="best")
    if evader_activity.size:
        alert_t = np.arange(evader_activity.size, dtype=np.float64) * float(dt)
        ax_alert = axes[0].twinx()
        ax_alert.plot(alert_t, evader_activity, color="tab:green", alpha=0.35, linewidth=1.2, label="alert activity")
        ax_alert.set_ylabel("alert activity")
        ax_alert.set_ylim(-0.05, 1.05)
        ax_alert.legend(loc="upper right")
    if mode_history.size > 1:
        switches = np.where(np.diff(mode_history) != 0)[0] + 1
        for switch_idx in switches:
            switch_time = float(switch_idx) * float(dt)
            for ax in axes:
                ax.axvline(switch_time, color="tab:red", linestyle=":", linewidth=0.9, alpha=0.65)
            axes[0].text(
                switch_time,
                float(np.nanmax(distances)) * 0.88,
                "mode %d->%d" % (mode_history[switch_idx - 1], mode_history[switch_idx]),
                rotation=90,
                va="top",
                fontsize=8,
                color="tab:red",
            )

    axes[1].plot(t, speed, linewidth=1.6, color="tab:purple")
    axes[1].set_ylabel("relative speed / m/s")

    axes[2].plot(t, pursuer_fuel, linewidth=1.6, label="pursuer fuel proxy")
    axes[2].plot(t, evader_fuel, linewidth=1.6, label="evader fuel proxy")
    axes[2].set_ylabel("cumulative fuel")
    axes[2].legend(loc="best")

    if u_p_norm.size and u_e_norm.size:
        axes[3].plot(ctrl_t, u_p_norm, linewidth=1.4, label="|u_p|")
        axes[3].plot(ctrl_t, u_e_norm, linewidth=1.4, label="|u_e|")
        axes[3].legend(loc="best")
    axes[3].set_ylabel("accel / m/s^2")
    axes[3].set_xlabel("time / s")

    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=180)
    plt.close(fig)


def _save_animation(anim, save_path: Optional[str], fps: int) -> None:
    if not save_path:
        return
    from matplotlib.animation import PillowWriter
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(path), writer=PillowWriter(fps=max(fps, 1)))


def animate_relative_trajectory(relative_traj: np.ndarray, save_path: Optional[str], dt: float,
                                intercept_radius: float = 20.0, fps: int = 8, show: bool = False) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    pos_m = np.asarray(relative_traj, dtype=np.float64)[:, :3]
    pos = pos_m / 1000.0
    distances = np.linalg.norm(pos_m, axis=1) / 1000.0
    xlim, ylim, zlim = axis_limits(
        np.vstack([pos, np.zeros((1, 3), dtype=np.float64)]),
        min_span=max(1.0, min(8.0, float(distances[0]))),
    )

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    set_3d_limits(ax, xlim, ylim, zlim)
    ax.set_xlabel("x radial / km"); ax.set_ylabel("y along-track / km"); ax.set_zlabel("z cross-track / km")
    ax.scatter([0.0], [0.0], [0.0], marker="^", s=80, label="target/origin")
    line, = ax.plot([], [], [], linewidth=2.0, label="X_PE track")
    marker, = ax.plot([], [], [], marker="o", markersize=7, linestyle="None", label="current X_PE")
    title = ax.set_title("")
    ax.legend(loc="best")

    def init():
        line.set_data([], []); line.set_3d_properties([])
        marker.set_data([], []); marker.set_3d_properties([])
        title.set_text("")
        return line, marker, title

    def update(frame: int):
        data = pos[:frame + 1]
        line.set_data(data[:, 0], data[:, 1]); line.set_3d_properties(data[:, 2])
        marker.set_data([pos[frame, 0]], [pos[frame, 1]]); marker.set_3d_properties([pos[frame, 2]])
        title.set_text("Relative X_PE: t = %.1f s, distance = %.2f km" % (frame * dt, distances[frame]))
        return line, marker, title

    anim = FuncAnimation(fig, update, frames=len(pos), init_func=init, interval=int(1000 / max(fps, 1)), blit=False)
    _save_animation(anim, save_path, fps)
    if show:
        plt.show()
    plt.close(fig)


def animate_local_satellite_tracks(pursuer_states: np.ndarray, evader_states: np.ndarray, save_path: Optional[str],
                                   dt: float, fps: int = 8, show: bool = False, view_mode: str = "target_drift_removed") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    pursuer = np.asarray(pursuer_states, dtype=np.float64)[:, :3]
    evader = np.asarray(evader_states, dtype=np.float64)[:, :3]
    if view_mode == "target_drift_removed":
        plot_pursuer, plot_evader = target_drift_removed_positions(pursuer, evader)
    elif view_mode == "drift_removed":
        plot_pursuer, plot_evader = drift_removed_positions(pursuer, evader)
    elif view_mode == "comoving":
        plot_pursuer, plot_evader = co_moving_positions(pursuer, evader)
    elif view_mode == "raw":
        plot_pursuer, plot_evader = pursuer, evader
    else:
        plot_pursuer, plot_evader = pursuer, evader
    distances = np.linalg.norm(pursuer - evader, axis=1) / 1000.0
    plot_pursuer = plot_pursuer / 1000.0
    plot_evader = plot_evader / 1000.0
    if view_mode == "target_drift_removed":
        xlim, ylim, zlim = fixed_km_window(4.0)
    else:
        xlim, ylim, zlim = axis_limits(
            np.vstack([plot_pursuer, plot_evader]),
            min_span=max(1.0, min(8.0, float(distances[0]))),
        )

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    set_3d_limits(ax, xlim, ylim, zlim)
    ax.set_xlabel("local x / km"); ax.set_ylabel("local y / km"); ax.set_zlabel("local z / km")
    pursuer_line, = ax.plot([], [], [], linewidth=2.0, label="pursuer track")
    evader_line, = ax.plot([], [], [], linewidth=2.0, label="evader track")
    pursuer_marker, = ax.plot([], [], [], marker="^", markersize=8, linestyle="None", label="pursuer")
    evader_marker, = ax.plot([], [], [], marker="s", markersize=7, linestyle="None", label="evader")
    connect_line, = ax.plot([], [], [], linestyle="--", linewidth=1.0, alpha=0.65, label="separation")
    title = ax.set_title("")
    ax.legend(loc="best")

    def init():
        for obj in [pursuer_line, evader_line, pursuer_marker, evader_marker, connect_line]:
            obj.set_data([], []); obj.set_3d_properties([])
        title.set_text("")
        return pursuer_line, evader_line, pursuer_marker, evader_marker, connect_line, title

    def update(frame: int):
        p = plot_pursuer[:frame + 1]; e = plot_evader[:frame + 1]
        pursuer_line.set_data(p[:, 0], p[:, 1]); pursuer_line.set_3d_properties(p[:, 2])
        evader_line.set_data(e[:, 0], e[:, 1]); evader_line.set_3d_properties(e[:, 2])
        pursuer_marker.set_data([plot_pursuer[frame, 0]], [plot_pursuer[frame, 1]]); pursuer_marker.set_3d_properties([plot_pursuer[frame, 2]])
        evader_marker.set_data([plot_evader[frame, 0]], [plot_evader[frame, 1]]); evader_marker.set_3d_properties([plot_evader[frame, 2]])
        connect_line.set_data([plot_pursuer[frame, 0], plot_evader[frame, 0]], [plot_pursuer[frame, 1], plot_evader[frame, 1]])
        connect_line.set_3d_properties([plot_pursuer[frame, 2], plot_evader[frame, 2]])
        title.set_text("Local LVLH: t = %.1f s, separation = %.2f km" % (frame * dt, distances[frame]))
        return pursuer_line, evader_line, pursuer_marker, evader_marker, connect_line, title

    anim = FuncAnimation(fig, update, frames=len(pursuer), init_func=init, interval=int(1000 / max(fps, 1)), blit=False)
    _save_animation(anim, save_path, fps)
    if show:
        plt.show()
    plt.close(fig)


def plot_inertial_satellite_tracks(relative_traj: np.ndarray, save_path: str, dt: float, mean_motion: float,
                                   altitude_m: float = 500000.0, title: str = "LEO satellite trajectories") -> None:
    pursuer, evader = split_symmetric_pair(relative_traj)
    plot_local_satellite_tracks(pursuer, evader, save_path, title="Local LVLH two-satellite trajectories")


def animate_inertial_satellite_tracks(relative_traj: np.ndarray, save_path: Optional[str], dt: float, mean_motion: float,
                                      altitude_m: float = 500000.0, fps: int = 8, show: bool = False) -> None:
    pursuer, evader = split_symmetric_pair(relative_traj)
    animate_local_satellite_tracks(pursuer, evader, save_path, dt=dt, fps=fps, show=show)


def save_episode_metrics(result: dict, save_path: str, dt: float) -> dict:
    distances = np.asarray(result["distances"], dtype=np.float64)
    pursuer = np.asarray(result.get("pursuer_trajectory", []), dtype=np.float64)
    evader = np.asarray(result.get("evader_trajectory", []), dtype=np.float64)
    metrics = {
        "steps": int(result["steps"]),
        "total_time_s": float(result["steps"] * dt),
        "intercepted": bool(result["intercepted"]),
        "initial_distance_m": float(distances[0]),
        "terminal_distance_m": float(distances[-1]),
        "min_distance_m": float(np.min(distances)),
        "pursuer_fuel": float(result["pursuer_fuel"][-1]),
        "evader_fuel": float(result["evader_fuel"][-1]),
    }
    if pursuer.size and evader.size:
        metrics.update(
            {
                "initial_pursuer_position_m": pursuer[0, :3].astype(float).tolist(),
                "initial_evader_position_m": evader[0, :3].astype(float).tolist(),
                "final_pursuer_position_m": pursuer[-1, :3].astype(float).tolist(),
                "final_evader_position_m": evader[-1, :3].astype(float).tolist(),
            }
        )
    activity = np.asarray(result.get("final_info", {}).get("evader_activity_history", []), dtype=np.float64)
    if activity.size and np.any(activity > 0.5):
        metrics["evader_alert_trigger_step"] = int(np.argmax(activity > 0.5))
        metrics["evader_alert_trigger_time_s"] = float(metrics["evader_alert_trigger_step"] * dt)
    modes = np.asarray(result.get("final_info", {}).get("mode_history", []), dtype=np.int64)
    if modes.size > 1:
        switches = np.where(np.diff(modes) != 0)[0] + 1
        metrics["mode_switches"] = [
            {
                "step": int(idx),
                "time_s": float(idx * dt),
                "from_mode": int(modes[idx - 1]),
                "to_mode": int(modes[idx]),
            }
            for idx in switches
        ]
    Path(save_path).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def save_test_visualizations(relative_states: np.ndarray, output_dir: Path, dt: float, mean_motion: float,
                             intercept_radius: float, fps: int = 8, altitude_m: float = 500000.0,
                             show: bool = False, pursuer_states: Optional[np.ndarray] = None,
                             evader_states: Optional[np.ndarray] = None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    relative_png = output_dir / "relative_chase_ep1.png"
    satellite_png = output_dir / "satellite_trajectories_ep1.png"
    relative_gif = output_dir / "relative_chase_ep1.gif"
    satellite_gif = output_dir / "satellite_trajectories_ep1.gif"

    plot_relative_trajectory(relative_states, str(relative_png), intercept_radius=intercept_radius)
    if pursuer_states is None or evader_states is None:
        pursuer_states, evader_states = split_symmetric_pair(relative_states)
    plot_local_satellite_tracks(pursuer_states, evader_states, str(satellite_png))
    animate_relative_trajectory(relative_states, str(relative_gif), dt=dt, intercept_radius=intercept_radius, fps=fps, show=False)
    animate_local_satellite_tracks(pursuer_states, evader_states, str(satellite_gif), dt=dt, fps=fps, show=show)

    return {
        "relative_plot": str(relative_png),
        "satellite_plot": str(satellite_png),
        "relative_animation": str(relative_gif),
        "satellite_animation": str(satellite_gif),
    }
