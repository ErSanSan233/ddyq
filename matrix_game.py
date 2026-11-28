"""用线性规划求解二人零和矩阵博弈。

设支付矩阵为 A，A[i, j] 是行玩家采取行动 i、列玩家采取行动 j 时
行玩家的收益。行玩家最大化博弈值，列玩家最小化博弈值。双方问题分别
交给 SciPy HiGHS 线性规划求解器，并交叉校验两个博弈值及均衡不等式。

理论依据：von Neumann (1928)；Raghavan (1994)。
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class MatrixGameSolution:
    """零和矩阵博弈的数值解。"""
    value: float               # 行玩家 LP 求得的博弈值
    row_strategy: np.ndarray   # 行玩家最优混合策略
    col_strategy: np.ndarray   # 列玩家最优混合策略
    value_check: float         # 列玩家 LP 独立求得的博弈值
    max_violation: float       # 均衡不等式及两侧博弈值的最大误差


def solve_zero_sum_matrix_game(A, tol=1e-7):
    """求解零和矩阵博弈。

    行玩家 LP：变量为 (p, v)，最大化 v，满足 p @ A >= v * 1。
    列玩家 LP：变量为 (q, w)，最小化 w，满足 A @ q <= w * 1。
    两者的策略均为非负且总和为 1，博弈值变量不设上下界。
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError("支付矩阵必须是非空二维矩阵")
    if not np.isfinite(A).all():
        raise ValueError("支付矩阵不能包含 NaN 或无穷值")
    m, n = A.shape

    # 对每一列 j：v - sum_i p_i * A[i, j] <= 0。
    row_result = linprog(
        c=np.r_[np.zeros(m), -1.0],
        A_ub=np.column_stack((-A.T, np.ones(n))),
        b_ub=np.zeros(n),
        A_eq=np.array([np.r_[np.ones(m), 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0, None)] * m + [(None, None)],
        method="highs",
    )
    if not row_result.success:
        raise ValueError(f"行玩家线性规划求解失败：{row_result.message}")

    # 对每一行 i：sum_j A[i, j] * q_j - w <= 0。
    col_result = linprog(
        c=np.r_[np.zeros(n), 1.0],
        A_ub=np.column_stack((A, -np.ones(m))),
        b_ub=np.zeros(m),
        A_eq=np.array([np.r_[np.ones(n), 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0, None)] * n + [(None, None)],
        method="highs",
    )
    if not col_result.success:
        raise ValueError(f"列玩家线性规划求解失败：{col_result.message}")

    p = np.clip(row_result.x[:m], 0.0, None)
    q = np.clip(col_result.x[:n], 0.0, None)
    p /= p.sum()
    q /= q.sum()
    value = float(row_result.x[-1])
    value_check = float(col_result.x[-1])

    # 行玩家保证每列收益 >= v；列玩家保证每行收益 <= v。
    violation = max(
        float(np.max(value - p @ A)),
        float(np.max(A @ q - value)),
        abs(float(p @ A @ q) - value),
        abs(value - value_check),
    )
    if violation > tol:
        raise ValueError(f"均衡校验失败，最大违反量 {violation:.3e}")

    return MatrixGameSolution(value, p, q, value_check, violation)


def verify_equilibrium(A, p, q, value, tol=1e-6):
    """独立验证一组策略是否构成数值容差内的纳什均衡。"""
    A = np.asarray(A, dtype=float)
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    assert abs(p.sum() - 1.0) < tol and abs(q.sum() - 1.0) < tol
    assert p.min() >= -tol and q.min() >= -tol
    assert float((p @ A).min()) >= value - tol
    assert float((A @ q).max()) <= value + tol
    assert abs(float(p @ A @ q) - value) <= tol
    return True


def _run_tests():
    """用已知答案及随机矩阵验证求解器。"""
    # 石头剪刀布：值 0，双方均匀混合。
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
    sol = solve_zero_sum_matrix_game(rps)
    assert abs(sol.value) < 1e-8, sol.value
    assert np.allclose(sol.row_strategy, 1 / 3, atol=1e-6)
    assert np.allclose(sol.col_strategy, 1 / 3, atol=1e-6)
    verify_equilibrium(rps, sol.row_strategy, sol.col_strategy, sol.value)

    # 匹配硬币：值 0，均匀混合。
    matching = np.array([[1, -1], [-1, 1]], dtype=float)
    sol = solve_zero_sum_matrix_game(matching)
    assert abs(sol.value) < 1e-8
    assert np.allclose(sol.row_strategy, 0.5, atol=1e-6)

    # 严格优势策略：纯策略均衡，值为 3。
    dominance = np.array([[1, 2], [3, 4]], dtype=float)
    sol = solve_zero_sum_matrix_game(dominance)
    assert abs(sol.value - 3.0) < 1e-8, sol.value
    assert np.allclose(sol.row_strategy, [0, 1], atol=1e-6)
    assert np.allclose(sol.col_strategy, [1, 0], atol=1e-6)

    # 已知的 3x3 混合均衡例子：值 0。
    known = np.array([[0, 1, -2], [-1, 0, 3], [2, -3, 0]], dtype=float)
    sol = solve_zero_sum_matrix_game(known)
    assert abs(sol.value) < 1e-8, sol.value
    verify_equilibrium(known, sol.row_strategy, sol.col_strategy, sol.value)

    # 随机矩阵：验证均衡条件与两侧 LP 值的一致性。
    rng = np.random.default_rng(20261128)
    for _ in range(50):
        m = int(rng.integers(2, 7))
        n = int(rng.integers(2, 7))
        A = rng.integers(-4, 5, size=(m, n)).astype(float)
        sol = solve_zero_sum_matrix_game(A)
        verify_equilibrium(A, sol.row_strategy, sol.col_strategy, sol.value)
        assert abs(sol.value - sol.value_check) < 1e-6

    # 值应落在矩阵最小值与最大值之间。
    for _ in range(20):
        A = rng.normal(size=(5, 5))
        sol = solve_zero_sum_matrix_game(A)
        assert A.min() - 1e-8 <= sol.value <= A.max() + 1e-8

    print("matrix_game: 全部自测通过")


if __name__ == "__main__":
    _run_tests()
