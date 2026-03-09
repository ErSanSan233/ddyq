from enum import IntEnum
from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np


class Move(IntEnum):
    YUN_QI = 0
    PA = 1
    SHENG_LONG_QUAN = 2
    PING_XING_FANG = 3
    JIU_YIN_BAI_GU_ZHAO = 4
    JIAO_CHA_FANG = 5
    TIAN_BENG_DI_LIE = 6
    TOU_FANG = 7
    TIAN_BENG_DI_LIE_SHAN_GUANG_BO = 8

    @property
    def name_cn(self) -> str:
        names = {
            0: "运气",
            1: "啪",
            2: "升龙拳",
            3: "平行防",
            4: "九阴白骨爪",
            5: "交叉防",
            6: "天崩地裂",
            7: "头防",
            8: "天崩地裂闪光波",
        }
        return names[self]

    @property
    def energy_cost(self) -> int:
        costs = {
            0: 0,
            1: 1,
            2: 2,
            3: 0,
            4: 3,
            5: 0,
            6: 4,
            7: 1,
            8: 6,
        }
        return costs[self]

    @property
    def is_attack(self) -> bool:
        return self in [
            Move.PA,
            Move.SHENG_LONG_QUAN,
            Move.JIU_YIN_BAI_GU_ZHAO,
            Move.TIAN_BENG_DI_LIE,
            Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO,
        ]

    @property
    def is_defense(self) -> bool:
        return self in [
            Move.PING_XING_FANG,
            Move.JIAO_CHA_FANG,
            Move.TOU_FANG,
        ]

    @property
    def is_charge(self) -> bool:
        return self == Move.YUN_QI


DEFENSE_TABLE = {
    Move.PA: {Move.PING_XING_FANG, Move.TOU_FANG},
    Move.SHENG_LONG_QUAN: {Move.PING_XING_FANG, Move.TOU_FANG},
    Move.JIU_YIN_BAI_GU_ZHAO: {Move.JIAO_CHA_FANG, Move.TOU_FANG},
    Move.TIAN_BENG_DI_LIE: {Move.TOU_FANG},
    Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO: set(),
}


@dataclass
class GameState:
    player1_energy: int = 0
    player2_energy: int = 0
    history: List[Tuple[Move, Move]] = None
    is_terminal: bool = False
    winner: Optional[int] = None

    def __post_init__(self):
        if self.history is None:
            self.history = []

    def copy(self) -> "GameState":
        return GameState(
            player1_energy=self.player1_energy,
            player2_energy=self.player2_energy,
            history=list(self.history) if self.history else [],
            is_terminal=self.is_terminal,
            winner=self.winner,
        )

    def get_valid_moves(self, player: int) -> List[Move]:
        energy = self.player1_energy if player == 1 else self.player2_energy
        valid = []
        for move in Move:
            if move.energy_cost <= energy:
                valid.append(move)
        return valid

    def to_observation(self, player: int) -> np.ndarray:
        if player == 1:
            my_energy = self.player1_energy
            opp_energy = self.player2_energy
        else:
            my_energy = self.player2_energy
            opp_energy = self.player1_energy

        # 计算当前回合数
        num_turns = len(self.history)
        
        obs = np.zeros(30, dtype=np.float32)  # 20(能量) + 10(回合数) = 30
        
        # 编码自身能量 (0-9)
        my_energy = min(my_energy, 9)
        obs[my_energy] = 1.0
        
        # 编码对手能量 (10-19)
        opp_energy = min(opp_energy, 9)
        obs[10 + opp_energy] = 1.0
        
        # 编码回合数 (20-29)
        # 回合数范围 0-99，映射到 0-9
        turn_code = min(num_turns, 99) // 10  # 0-9
        obs[20 + turn_code] = 1.0
        
        return obs


class DaDaYunQiEnv:
    MAX_ENERGY = 10
    MAX_TURNS = 100

    def __init__(self):
        self.state = GameState()
        self.current_player = 1

    def reset(self) -> Tuple[np.ndarray, GameState]:
        self.state = GameState()
        self.current_player = 1
        return self.state.to_observation(1), self.state.copy()

    def get_valid_moves(self, player: int = None) -> List[Move]:
        if player is None:
            player = self.current_player
        return self.state.get_valid_moves(player)

    def get_valid_moves_mask(self, player: int = None) -> np.ndarray:
        if player is None:
            player = self.current_player
        valid = self.get_valid_moves(player)
        mask = np.zeros(len(Move), dtype=np.float32)
        for move in valid:
            mask[move] = 1.0
        return mask

    def step(self, move1: Move, move2: Move) -> Tuple[GameState, bool, Optional[int]]:
        if self.state.is_terminal:
            raise ValueError("Game is already over")

        e1 = self.state.player1_energy
        e2 = self.state.player2_energy

        if move1.energy_cost > e1:
            self.state.is_terminal = True
            self.state.winner = 2
            return self.state.copy(), True, 2

        if move2.energy_cost > e2:
            self.state.is_terminal = True
            self.state.winner = 1
            return self.state.copy(), True, 1

        self.state.history.append((move1, move2))

        # 检查最大回合数
        if len(self.state.history) >= self.MAX_TURNS:
            self.state.is_terminal = True
            self.state.winner = None  # 平局
            return self.state.copy(), True, None

        self.state.player1_energy -= move1.energy_cost
        self.state.player2_energy -= move2.energy_cost

        if move1 == Move.YUN_QI:
            self.state.player1_energy = min(
                self.state.player1_energy + 1, self.MAX_ENERGY
            )
        if move2 == Move.YUN_QI:
            self.state.player2_energy = min(
                self.state.player2_energy + 1, self.MAX_ENERGY
            )

        result = self._resolve_combat(move1, move2)

        if result is not None:
            self.state.is_terminal = True
            self.state.winner = result
            return self.state.copy(), True, result

        return self.state.copy(), False, None

    def _resolve_combat(self, move1: Move, move2: Move) -> Optional[int]:
        if move1 == Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO:
            if move2 == Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO:
                return None
            return 1

        if move2 == Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO:
            return 2

        if move1.is_attack and move2.is_attack:
            if move1.energy_cost > move2.energy_cost:
                return 1
            elif move2.energy_cost > move1.energy_cost:
                return 2
            else:
                return None

        if move1.is_attack:
            if move2 in DEFENSE_TABLE.get(move1, set()):
                return None
            else:
                return 1

        if move2.is_attack:
            if move1 in DEFENSE_TABLE.get(move2, set()):
                return None
            else:
                return 2

        return None

    def simulate(self, move1: Move, move2: Move) -> Tuple[GameState, bool, Optional[int]]:
        state_copy = self.state.copy()
        result_state, done, winner = self.step(move1, move2)
        self.state = state_copy
        return result_state, done, winner

    def get_state(self) -> GameState:
        return self.state.copy()

    def set_state(self, state: GameState):
        self.state = state.copy()

    def render(self):
        print(f"玩家1能量: {self.state.player1_energy}")
        print(f"玩家2能量: {self.state.player2_energy}")
        if self.state.history:
            print("历史记录:")
            for i, (m1, m2) in enumerate(self.state.history):
                print(f"  回合{i+1}: 玩家1[{m1.name_cn}] vs 玩家2[{m2.name_cn}]")
        if self.state.is_terminal:
            if self.state.winner:
                print(f"游戏结束! 玩家{self.state.winner}获胜!")
            else:
                print("游戏结束! 平局!")
        print()


def test_game():
    env = DaDaYunQiEnv()
    env.reset()
    env.render()

    print("=== 测试1: 运气积攒能量 ===")
    env.step(Move.YUN_QI, Move.YUN_QI)
    env.render()

    print("=== 测试2: 啪攻击成功 ===")
    env.step(Move.PA, Move.YUN_QI)
    env.render()

    env.reset()
    print("=== 测试3: 平行防抵挡啪 ===")
    env.step(Move.YUN_QI, Move.YUN_QI)
    env.step(Move.PA, Move.PING_XING_FANG)
    env.render()

    env.reset()
    print("=== 测试4: 升龙拳击败啪 ===")
    env.step(Move.YUN_QI, Move.YUN_QI)
    env.step(Move.YUN_QI, Move.YUN_QI)
    env.step(Move.SHENG_LONG_QUAN, Move.PA)
    env.render()

    env.reset()
    print("=== 测试5: 天崩地裂闪光波直接获胜 ===")
    for _ in range(6):
        env.step(Move.YUN_QI, Move.YUN_QI)
    env.step(Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO, Move.YUN_QI)
    env.render()


if __name__ == "__main__":
    test_game()
