from typing import Optional, Tuple
import numpy as np


def _symmetrize(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P + P.T)


def _safe_pinv(R: np.ndarray, regularization: float = 1e-6) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    return np.linalg.pinv(R + regularization * np.eye(R.shape[0]))


def _limit_norm(u: np.ndarray, max_norm: Optional[float]) -> np.ndarray:
    u = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
    if max_norm is not None:
        norm = float(np.linalg.norm(u))
        if norm > max_norm:
            u = u / (norm + 1e-12) * max_norm
    return u.astype(np.float64)


def solve_finite_horizon_riccati(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    S: np.ndarray,
    dt: float,
    horizon_steps: int,
    regularization: float = 1e-6,
) -> np.ndarray:
    """有限时域 LQR Riccati 方程后向积分。

    这个函数保留给完全信息 LQR 基线使用。真正的零和微分博弈请使用
    solve_zero_sum_game_riccati。
    """
    n = A.shape[0]
    P_seq = np.zeros((horizon_steps + 1, n, n), dtype=np.float64)
    P = _symmetrize(S.astype(np.float64))
    P_seq[-1] = P

    R_inv = _safe_pinv(R, regularization)

    for k in range(horizon_steps - 1, -1, -1):
        F = A.T @ P + P @ A - P @ B @ R_inv @ B.T @ P + Q
        P = _symmetrize(P + dt * F)
        P = np.nan_to_num(P, nan=0.0, posinf=1e6, neginf=-1e6)
        P = np.clip(P, -1e6, 1e6)
        P_seq[k] = P
    return P_seq


def solve_zero_sum_game_riccati(
    A: np.ndarray,
    B_p: np.ndarray,
    B_e: np.ndarray,
    Q: np.ndarray,
    R_p: np.ndarray,
    R_e: np.ndarray,
    S: np.ndarray,
    dt: float,
    horizon_steps: int,
    regularization: float = 1e-6,
    max_abs: float = 1e6,
) -> np.ndarray:
    """有限时域线性二次零和微分博弈 Riccati 方程后向积分。

    系统：
        x_dot = A x + B_p u_p + B_e u_e

    零和指标：
        J = 1/2 x(tf)^T S x(tf)
          + 1/2 int [x^T Q x + u_p^T R_p u_p - u_e^T R_e u_e] dt

    追击方最小化 J，逃逸方最大化 J。对应鞍点反馈：
        u_p* = - R_p^{-1} B_p^T P x
        u_e* =   R_e^{-1} B_e^T P x

    Riccati 方程：
        P_dot + A^T P + P A + Q
        - P B_p R_p^{-1} B_p^T P
        + P B_e R_e^{-1} B_e^T P = 0
        P(tf) = S

    返回 P_seq，形状为 (horizon_steps + 1, state_dim, state_dim)，P_seq[0]
    对应当前时刻。
    """
    n = A.shape[0]
    P_seq = np.zeros((horizon_steps + 1, n, n), dtype=np.float64)
    P = _symmetrize(np.asarray(S, dtype=np.float64))
    P_seq[-1] = P

    R_p_inv = _safe_pinv(R_p, regularization)
    R_e_inv = _safe_pinv(R_e, regularization)

    for k in range(horizon_steps - 1, -1, -1):
        pursuit_term = P @ B_p @ R_p_inv @ B_p.T @ P
        evasion_term = P @ B_e @ R_e_inv @ B_e.T @ P
        F = A.T @ P + P @ A + Q - pursuit_term + evasion_term
        P = _symmetrize(P + dt * F)
        P = np.nan_to_num(P, nan=0.0, posinf=max_abs, neginf=-max_abs)
        P = np.clip(P, -max_abs, max_abs)
        P_seq[k] = P
    return P_seq


def zero_sum_feedback_controls(
    x: np.ndarray,
    P: np.ndarray,
    B_p: np.ndarray,
    B_e: np.ndarray,
    R_p: np.ndarray,
    R_e: np.ndarray,
    max_norm_p: Optional[float] = None,
    max_norm_e: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """由零和微分博弈 Riccati 矩阵计算双方鞍点反馈控制。"""
    x = np.asarray(x, dtype=np.float64)
    R_p_inv = _safe_pinv(R_p)
    R_e_inv = _safe_pinv(R_e)
    u_p = -R_p_inv @ B_p.T @ P @ x
    u_e = R_e_inv @ B_e.T @ P @ x
    u_p = _limit_norm(u_p, max_norm_p)
    u_e = _limit_norm(u_e, max_norm_e)
    return u_p, u_e


def feedback_control(
    x: np.ndarray,
    P: np.ndarray,
    B: np.ndarray,
    R: np.ndarray,
    sign: float = -1.0,
    max_norm: Optional[float] = None,
) -> np.ndarray:
    """LQR/启发式反馈控制，保留给旧基线调用。"""
    R_inv = _safe_pinv(R)
    u = sign * (R_inv @ B.T @ P @ x)
    return _limit_norm(u, max_norm)
