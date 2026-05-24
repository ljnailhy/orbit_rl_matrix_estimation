from typing import Dict, List
import numpy as np


def summarize_episodes(infos: List[Dict]) -> Dict:
    if not infos:
        return {}
    terminal_distances = np.array([i["distance"] for i in infos], dtype=float)
    fuels = np.array([i["pursuer_fuel"] for i in infos], dtype=float)
    evader_fuels = np.array([i.get("evader_fuel", 0.0) for i in infos], dtype=float)
    ident_errors = np.array([i["param_mse_log"] for i in infos], dtype=float)
    intercepted = np.array([i["intercepted"] for i in infos], dtype=bool)
    pred_r = np.array([i.get("pred_r_e_diag", [i.get("pred_r_e", np.nan)]) for i in infos], dtype=float)
    true_r = np.array([i.get("true_r_e_diag", [i.get("true_r_e", np.nan)]) for i in infos], dtype=float)
    pred_params = np.array([i.get("pred_params", i.get("pred_r_e_diag", [i.get("pred_r_e", np.nan)])) for i in infos], dtype=float)
    true_params = np.array([i.get("true_params", i.get("true_r_e_diag", [i.get("true_r_e", np.nan)])) for i in infos], dtype=float)
    abs_r_e_error = np.abs(pred_r - true_r)
    rel_r_e_error = abs_r_e_error / np.maximum(np.abs(true_r), 1e-9)
    abs_param_error = np.abs(pred_params - true_params)
    rel_param_error = abs_param_error / np.maximum(np.abs(true_params), 1e-9)
    return {
        "episodes": len(infos),
        "intercept_success_rate": float(intercepted.mean()),
        "mean_terminal_distance": float(terminal_distances.mean()),
        "median_terminal_distance": float(np.median(terminal_distances)),
        "mean_min_distance": float(np.mean([np.min(np.linalg.norm(i["trajectory"][:, :3], axis=1)) for i in infos if "trajectory" in i] or [np.nan])),
        "mean_pursuer_fuel": float(fuels.mean()),
        "mean_evader_fuel": float(evader_fuels.mean()),
        "mean_log_param_mse": float(ident_errors.mean()),
        "mean_pred_r_e": float(np.nanmean(pred_r)),
        "mean_true_r_e": float(np.nanmean(true_r)),
        "mean_pred_r_e_diag": np.nanmean(pred_r, axis=0).tolist(),
        "mean_true_r_e_diag": np.nanmean(true_r, axis=0).tolist(),
        "mean_abs_r_e_error": float(np.nanmean(abs_r_e_error)),
        "mean_relative_r_e_error": float(np.nanmean(rel_r_e_error)),
        "mean_abs_param_error": float(np.nanmean(abs_param_error)),
        "mean_relative_param_error": float(np.nanmean(rel_param_error)),
    }
