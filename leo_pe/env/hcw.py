from typing import Tuple
import numpy as np


def hcw_matrices(mean_motion: float) -> Tuple[np.ndarray, np.ndarray]:
    """返回 HCW/CW 相对运动线性系统矩阵 A, B。

    状态 X = [x, y, z, vx, vy, vz]^T，控制输入为三轴加速度。
    x/y/z 分别表示 LVLH 坐标系下径向、沿轨、法向方向。
    """
    n = float(mean_motion)
    A = np.array(
        [
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [3 * n * n, 0, 0, 0, 2 * n, 0],
            [0, 0, 0, -2 * n, 0, 0],
            [0, 0, -n * n, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    return A, B


def double_integrator_matrices() -> Tuple[np.ndarray, np.ndarray]:
    """返回三维局部相对双积分模型矩阵 A, B。

    状态仍为 X = [x, y, z, vx, vy, vz]^T，控制输入仍为三轴加速度。
    它可以看作小范围相对运动或一般三维追逃问题的线性化模型。
    """
    A = np.array(
        [
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    return A, B


def state_derivative(x_pe: np.ndarray, u_p: np.ndarray, u_e: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """HCW 追逃相对动力学。

    本项目统一采用参考论文中的相对状态定义：
        X_PE = X_P - X_E
    其中 P 为追击/拦截星，E 为逃逸/目标星。

    因此相对动力学为：
        X_dot_PE = A X_PE + B U_P - B U_E
    """
    return A @ x_pe + B @ u_p - B @ u_e


def propagate_euler(x: np.ndarray, u_p: np.ndarray, u_e: np.ndarray, A: np.ndarray, B: np.ndarray, dt: float) -> np.ndarray:
    return x + dt * state_derivative(x, u_p, u_e, A, B)


def propagate_rk4(x: np.ndarray, u_p: np.ndarray, u_e: np.ndarray, A: np.ndarray, B: np.ndarray, dt: float) -> np.ndarray:
    """四阶 Runge-Kutta 积分。控制在一个步长内视为常值。"""
    f = lambda y: state_derivative(y, u_p, u_e, A, B)
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def spacecraft_derivative(x: np.ndarray, u: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Single-spacecraft HCW dynamics in the LVLH frame.

    This is used only for visualization/logging of X_P and X_E separately.
    The control law is still computed from the relative state X_PE = X_P - X_E.
    """
    return A @ x + B @ u


def propagate_spacecraft_rk4(x: np.ndarray, u: np.ndarray, A: np.ndarray, B: np.ndarray, dt: float) -> np.ndarray:
    """RK4 propagation for one spacecraft in the local LVLH frame."""
    f = lambda y: spacecraft_derivative(y, u, A, B)
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
