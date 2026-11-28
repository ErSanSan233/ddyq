"""同时行动随机博弈的精确均衡求解。

理论依据
--------
「大大运气」是一个二人零和、完全信息、双方同时行动的有限阶段随机博弈
（stochastic game / Markov game）。此类博弈在每个状态下的阶段博弈是一个
零和矩阵博弈，其值与最优平稳策略满足 Shapley 算子不动点方程：

    V_t(s) = val_{a1, a2} [ r(s, a1, a2) + V_{t+1}(s') ]

其中 val(·) 是矩阵博弈的值（von Neumann 极小极大定理）。
对有限阶段博弈，从最后一阶段向前逆向归纳，每一阶段对每个状态解一个
矩阵博弈线性规划，即可得到精确的子博弈精炼纳什均衡
（Shapley, 1953；Kearns, Mansour & Singh, 2000；Filar & Vrieze, 1997）。

收益约定（零和）
----------------
胜方 +1，负方 -1，达到最大回合数为平局、收益 0。
原项目曾使用"平局双方各扣 0.5"和"按回合数缩放的胜负奖励"：前者不是零和，
后者与神经网络价值头的 tanh 输出范围冲突，且都会改变博弈本身。
为了严格定义并求解"最优策略"，这里求原始零和博弈的均衡。

通用性
------
求解器只依赖 FiniteHorizonSimultaneousGame 接口，与具体游戏规则解耦。
任何满足该接口的二人零和同时行动有限阶段博弈都可用同一求解器求解。
"""

import json
import pickle
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from game import Move, DaDaYunQiEnv, resolve_turn
from matrix_game import solve_zero_sum_matrix_game

ENERGY_LIMIT = DaDaYunQiEnv.MAX_ENERGY


# ---------------------------------------------------------------------------
# 通用接口
# ---------------------------------------------------------------------------

@dataclass
class JointResult:
    """一次联合行动的结果。"""
    next_state: Any      # 未结束时的后继状态；结束时为 None
    done: bool
    payoff: float        # 结束时的玩家1收益（零和）；未结束为 0


class FiniteHorizonSimultaneousGame(ABC):
    """二人零和、同时行动、有限阶段博弈的通用接口。

    约定：
    - 状态必须可哈希，且包含阶段信息（例如已进行回合数）。
    - states_at_stage(t) 在各阶段返回一一对应、顺序一致的状态序列，
      这样求解器才能比较相邻两层的值函数并在到达不动点时提前停止。
    - joint_step 对"本回合分胜负"和"达到最大回合数"都应返回 done=True，
      并给出玩家1的收益；未结束时返回下一阶段状态。
    """

    @abstractmethod
    def max_turns(self) -> int:
        """最大阶段数（回合数）。"""

    @abstractmethod
    def initial_state(self) -> Any:
        """初始状态。"""

    @abstractmethod
    def stage(self, state: Any) -> int:
        """状态所处阶段。"""

    @abstractmethod
    def states_at_stage(self, t: int) -> Iterable[Any]:
        """阶段 t 的全部状态。"""

    @abstractmethod
    def is_terminal(self, state: Any) -> bool:
        """状态是否已为终局（例如已达最大回合数）。"""

    @abstractmethod
    def terminal_payoff(self, state: Any) -> float:
        """终局状态下玩家1的收益。"""

    @abstractmethod
    def legal_actions(self, state: Any, player: int) -> Sequence[Any]:
        """指定玩家在该状态下的合法动作。"""

    @abstractmethod
    def joint_step(self, state: Any, a1: Any, a2: Any) -> JointResult:
        """执行一次联合行动。"""


@dataclass
class StagePolicy:
    """一个状态下双方的均衡混合策略。"""
    actions1: Tuple[Any, ...]
    probs1: np.ndarray
    actions2: Tuple[Any, ...]
    probs2: np.ndarray


@dataclass
class Solution:
    """博弈的精确解：每个状态的值与双方均衡策略。"""
    values: Dict[Any, float]
    policies: Dict[Any, StagePolicy]
    initial_state: Any
    stationary_from: Optional[int] = None  # 值函数从该阶段起可视为平稳（提前停止点）

    @property
    def initial_value(self) -> float:
        return self.values[self.initial_state]

    def save(self, path: str):
        # 只保存内置类型与 numpy 数组，避免 pickle 依赖类所在模块名，
        # 保证在作为脚本运行（__main__）保存后，其他模块也能正常加载。
        packed_policies = {
            s: (p.actions1, p.probs1, p.actions2, p.probs2)
            for s, p in self.policies.items()
        }
        with open(path, "wb") as f:
            pickle.dump({
                "values": self.values,
                "policies": packed_policies,
                "initial_state": self.initial_state,
                "stationary_from": self.stationary_from,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "Solution":
        with open(path, "rb") as f:
            data = pickle.load(f)
        policies = {
            s: StagePolicy(actions1, probs1, actions2, probs2)
            for s, (actions1, probs1, actions2, probs2) in data["policies"].items()
        }
        return cls(
            values=data["values"],
            policies=policies,
            initial_state=data["initial_state"],
            stationary_from=data.get("stationary_from"),
        )


# ---------------------------------------------------------------------------
# 逆向归纳求解器
# ---------------------------------------------------------------------------

def solve_finite_horizon(
    game: FiniteHorizonSimultaneousGame,
    tol: float = 1e-7,
    early_stop_tol: float = 1e-12,
    verbose: bool = True,
) -> Solution:
    """用逆向归纳精确求解有限阶段同时行动零和博弈。

    对 t = max_turns ... 0：
      1. 若状态为终局，直接取终局收益；
      2. 否则用下一阶段值函数构造该状态的支付矩阵，解零和矩阵博弈。

    若相邻两层的值函数完全相同（差小于 early_stop_tol），则递推已达到不动点；
    由于阶段矩阵只依赖下一层的值函数，更早阶段的值与均衡策略与该层一致，
    因此可以安全地复用并提前停止（这在数学上是恒等推导，不是近似）。
    """
    start = time.time()
    values: Dict[Any, float] = {}
    policies: Dict[Any, StagePolicy] = {}
    prev_layer_vals: Optional[List[float]] = None
    stationary_from: Optional[int] = None

    for t in range(game.max_turns(), -1, -1):
        states = list(game.states_at_stage(t))
        layer_vals: List[float] = []
        layer_policies: List[StagePolicy] = []

        for s in states:
            if game.is_terminal(s):
                v = float(game.terminal_payoff(s))
                values[s] = v
                layer_vals.append(v)
                layer_policies.append(None)
                continue

            a1 = tuple(game.legal_actions(s, 1))
            a2 = tuple(game.legal_actions(s, 2))
            M = np.zeros((len(a1), len(a2)))
            for i, x in enumerate(a1):
                for j, y in enumerate(a2):
                    r = game.joint_step(s, x, y)
                    M[i, j] = r.payoff if r.done else values[r.next_state]

            sol = solve_zero_sum_matrix_game(M, tol=tol)
            values[s] = sol.value
            layer_vals.append(sol.value)
            layer_policies.append(StagePolicy(a1, sol.row_strategy, a2, sol.col_strategy))

        # 写入本层策略
        for s, pol in zip(states, layer_policies):
            if pol is not None:
                policies[s] = pol

        # 不动点检测：与上一层（阶段 t+1）的值函数比较
        if prev_layer_vals is not None and len(prev_layer_vals) == len(layer_vals):
            diff = max(abs(a - b) for a, b in zip(layer_vals, prev_layer_vals)) if layer_vals else 0.0
            if diff < early_stop_tol:
                stationary_from = t
                # 更早阶段复用本层的值与策略（按接口约定的顺序一一对应）
                for tt in range(t - 1, -1, -1):
                    earlier = list(game.states_at_stage(tt))
                    for idx, s_early in enumerate(earlier):
                        values[s_early] = layer_vals[idx]
                        if layer_policies[idx] is not None:
                            policies[s_early] = layer_policies[idx]
                if verbose:
                    print(f"值函数已在阶段 {t} 达到不动点，更早阶段复用该解（max diff = {diff:.2e}）")
                break

        prev_layer_vals = layer_vals
        if verbose and (t % 10 == 0 or t == 0):
            print(f"已完成阶段 {t}，累计状态数 {len(values)}，用时 {time.time() - start:.1f}s")

    return Solution(
        values=values,
        policies=policies,
        initial_state=game.initial_state(),
        stationary_from=stationary_from,
    )


# ---------------------------------------------------------------------------
# 大大运气游戏适配
# ---------------------------------------------------------------------------

class DaDaYunQiGame(FiniteHorizonSimultaneousGame):
    """大大运气：状态为 (已进行回合数 t, 玩家1能量 e1, 玩家2能量 e2)。"""

    def __init__(self, max_turns: int = DaDaYunQiEnv.MAX_TURNS):
        self._max_turns = max_turns

    def max_turns(self) -> int:
        return self._max_turns

    def initial_state(self) -> Tuple[int, int, int]:
        return (0, 0, 0)

    def stage(self, state) -> int:
        return state[0]

    def states_at_stage(self, t: int):
        return [(t, e1, e2)
                for e1 in range(ENERGY_LIMIT + 1)
                for e2 in range(ENERGY_LIMIT + 1)]

    def is_terminal(self, state) -> bool:
        return state[0] >= self._max_turns

    def terminal_payoff(self, state) -> float:
        return 0.0  # 达到最大回合数，平局

    def legal_actions(self, state, player: int) -> Sequence[Move]:
        energy = state[1] if player == 1 else state[2]
        return [m for m in Move if m.energy_cost <= energy]

    def joint_step(self, state, a1: Move, a2: Move) -> JointResult:
        t, e1, e2 = state
        ne1, ne2, winner = resolve_turn(e1, e2, a1, a2, max_energy=ENERGY_LIMIT)
        if winner == 1:
            return JointResult(None, True, 1.0)
        if winner == 2:
            return JointResult(None, True, -1.0)
        if t + 1 >= self._max_turns:
            return JointResult(None, True, 0.0)
        return JointResult((t + 1, ne1, ne2), False, 0.0)


# ---------------------------------------------------------------------------
# 策略与对局评估
# ---------------------------------------------------------------------------

class EquilibriumPolicy:
    """按均衡混合策略采样出招（均衡通常是混合策略，必须按分布采样）。"""

    def __init__(self, solution: Solution, player: int):
        self.solution = solution
        self.player = player

    def sample(self, state, rng: np.random.Generator):
        pol = self.solution.policies[state]
        if self.player == 1:
            actions, probs = pol.actions1, pol.probs1
        else:
            actions, probs = pol.actions2, pol.probs2
        idx = int(rng.choice(len(actions), p=probs))
        return actions[idx]


class RandomPolicy:
    """在合法动作上均匀随机。"""

    def __init__(self, game: FiniteHorizonSimultaneousGame, player: int):
        self.game = game
        self.player = player

    def sample(self, state, rng: np.random.Generator):
        actions = self.game.legal_actions(state, self.player)
        return actions[int(rng.integers(len(actions)))]


def play_one_game(game, policy1, policy2, rng: np.random.Generator) -> int:
    """对局一次，返回 1（玩家1胜）/ -1（玩家2胜）/ 0（平局）。"""
    s = game.initial_state()
    while not game.is_terminal(s):
        a1 = policy1.sample(s, rng)
        a2 = policy2.sample(s, rng)
        r = game.joint_step(s, a1, a2)
        if r.done:
            return 1 if r.payoff > 0 else (-1 if r.payoff < 0 else 0)
        s = r.next_state
    payoff = game.terminal_payoff(s)
    return 1 if payoff > 0 else (-1 if payoff < 0 else 0)


def evaluate(game, policy1, policy2, num_games: int = 200, seed: int = 0) -> Dict[str, float]:
    """统计 policy1 对 policy2 的胜率、负率、平局率与平均收益。"""
    rng = np.random.default_rng(seed)
    wins = losses = draws = 0
    for _ in range(num_games):
        result = play_one_game(game, policy1, policy2, rng)
        if result == 1:
            wins += 1
        elif result == -1:
            losses += 1
        else:
            draws += 1
    return {
        "games": num_games,
        "win_rate": wins / num_games,
        "loss_rate": losses / num_games,
        "draw_rate": draws / num_games,
        "mean_payoff": (wins - losses) / num_games,
    }


# ---------------------------------------------------------------------------
# 正确性验证与主流程
# ---------------------------------------------------------------------------

def verify_solution(game: DaDaYunQiGame, sol: Solution) -> Dict[str, float]:
    """对精确解做独立正确性检查。"""
    # 1. 对称性：游戏对双方对称，应有 V(t, e1, e2) = -V(t, e2, e1)
    max_asym = 0.0
    for t in {0, 1, 7, 33, game.max_turns() - 1}:
        for e1 in range(ENERGY_LIMIT + 1):
            for e2 in range(ENERGY_LIMIT + 1):
                if (t, e1, e2) in sol.values and (t, e2, e1) in sol.values:
                    asym = abs(sol.values[(t, e1, e2)] + sol.values[(t, e2, e1)])
                    max_asym = max(max_asym, asym)

    # 2. 对角状态（双方能量相同）的值应为 0
    max_diag = 0.0
    for t in {0, 1, 50, game.max_turns() - 1}:
        for e in range(ENERGY_LIMIT + 1):
            if (t, e, e) in sol.values:
                max_diag = max(max_diag, abs(sol.values[(t, e, e)]))

    # 3. 必胜状态：玩家1能量 >= 6 且对手能量 < 6 时，终极攻击不可防御，值必为 1
    sure_win_violation = 0.0
    for t in {0, 1, 50, game.max_turns() - 1}:
        for e1 in range(6, ENERGY_LIMIT + 1):
            for e2 in range(0, 6):
                if (t, e1, e2) in sol.values:
                    sure_win_violation = max(sure_win_violation, abs(sol.values[(t, e1, e2)] - 1.0))
        # 对称的必败状态
        for e2 in range(6, ENERGY_LIMIT + 1):
            for e1 in range(0, 6):
                if (t, e1, e2) in sol.values:
                    sure_win_violation = max(sure_win_violation, abs(sol.values[(t, e1, e2)] + 1.0))

    # 4. 值域检查：所有值都应在 [-1, 1] 内
    max_abs_value = max(abs(v) for v in sol.values.values())

    return {
        "initial_value": sol.initial_value,
        "max_symmetry_violation": max_asym,
        "max_diagonal_violation": max_diag,
        "sure_win_violation": sure_win_violation,
        "max_abs_value": max_abs_value,
        "num_states": len(sol.values),
        "stationary_from": sol.stationary_from if sol.stationary_from is not None else -1,
    }


def describe_policy(sol: Solution, state) -> str:
    """把某状态的双方均衡策略整理成可读文本。"""
    pol = sol.policies[state]
    lines = [f"状态 {state}：值 = {sol.values[state]:+.4f}"]
    for player, actions, probs in ((1, pol.actions1, pol.probs1), (2, pol.actions2, pol.probs2)):
        parts = [f"{a.name_cn}={p:.3f}" for a, p in zip(actions, probs) if p > 1e-4]
        lines.append(f"  玩家{player}: " + ", ".join(parts))
    return "\n".join(lines)


def main():
    game = DaDaYunQiGame()
    print("开始精确求解（逆向归纳 + 每状态矩阵博弈 LP）...")
    start = time.time()
    sol = solve_finite_horizon(game, verbose=True)
    elapsed = time.time() - start
    print(f"求解完成，用时 {elapsed:.1f}s")

    report = verify_solution(game, sol)
    print("\n=== 正确性验证 ===")
    for k, v in report.items():
        print(f"  {k}: {v}")

    assert abs(report["initial_value"]) < 1e-6, "对称博弈的初始值应为 0"
    assert report["max_symmetry_violation"] < 1e-6, "对称性验证失败"
    assert report["max_diagonal_violation"] < 1e-6, "同能量状态的值应为 0"
    assert report["sure_win_violation"] < 1e-6, "必胜状态验证失败"
    assert report["max_abs_value"] <= 1.0 + 1e-9, "值域越界"

    sol.save("equilibrium.pkl")
    print("\n精确解已保存到 equilibrium.pkl")

    print("\n=== 初始状态与若干典型状态的均衡策略 ===")
    for s in [(0, 0, 0), (0, 1, 0), (0, 2, 1), (0, 3, 3), (0, 6, 0), (0, 6, 6)]:
        print(describe_policy(sol, s))

    print("\n=== 对局评估 ===")
    eq1 = EquilibriumPolicy(sol, 1)
    eq2 = EquilibriumPolicy(sol, 2)
    rand1 = RandomPolicy(game, 1)
    rand2 = RandomPolicy(game, 2)

    r_vs_random = evaluate(game, eq1, rand2, num_games=400, seed=1)
    print(f"精确策略(玩家1) vs 随机策略: {r_vs_random}")
    random_vs_eq = evaluate(game, rand1, eq2, num_games=400, seed=2)
    print(f"随机策略 vs 精确策略(玩家2): {random_vs_eq}")
    self_play = evaluate(game, eq1, eq2, num_games=400, seed=3)
    print(f"精确策略自对局: {self_play}")
    baseline = evaluate(game, rand1, rand2, num_games=400, seed=4)
    print(f"随机 vs 随机（对照）: {baseline}")

    assert self_play["mean_payoff"] == 0.0 or abs(self_play["mean_payoff"]) < 0.15, \
        "均衡自对局的平均收益应接近 0"

    summary = {
        "solve_seconds": elapsed,
        "verification": report,
        "eval_equilibrium_vs_random": r_vs_random,
        "eval_random_vs_equilibrium": random_vs_eq,
        "eval_equilibrium_self_play": self_play,
        "eval_random_baseline": baseline,
    }
    with open("equilibrium_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n摘要已保存到 equilibrium_summary.json")


if __name__ == "__main__":
    main()
