from enum import IntEnum
from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np


class Move(IntEnum):
    """游戏招式枚举"""
    YUN_QI = 0                # 运气（积攒能量）
    PA = 1                    # 啪（基础攻击）
    SHENG_LONG_QUAN = 2       # 升龙拳（中级攻击）
    PING_XING_FANG = 3        # 平行防（防御）
    JIU_YIN_BAI_GU_ZHAO = 4   # 九阴白骨爪（高级攻击）
    JIAO_CHA_FANG = 5         # 交叉防（防御）
    TIAN_BENG_DI_LIE = 6      # 天崩地裂（超级攻击）
    TOU_FANG = 7              # 头防（防御）
    TIAN_BENG_DI_LIE_SHAN_GUANG_BO = 8  # 天崩地裂闪光波（终极攻击）

    @property
    def name_cn(self) -> str:
        """获取招式的中文名称"""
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
        """获取招式的能量消耗"""
        costs = {
            0: 0,  # 运气
            1: 1,  # 啪
            2: 2,  # 升龙拳
            3: 0,  # 平行防
            4: 3,  # 九阴白骨爪
            5: 0,  # 交叉防
            6: 4,  # 天崩地裂
            7: 1,  # 头防
            8: 6,  # 天崩地裂闪光波
        }
        return costs[self]

    @property
    def is_attack(self) -> bool:
        """判断是否为攻击招式"""
        return self in [
            Move.PA,
            Move.SHENG_LONG_QUAN,
            Move.JIU_YIN_BAI_GU_ZHAO,
            Move.TIAN_BENG_DI_LIE,
            Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO,
        ]

    @property
    def is_defense(self) -> bool:
        """判断是否为防御招式"""
        return self in [
            Move.PING_XING_FANG,
            Move.JIAO_CHA_FANG,
            Move.TOU_FANG,
        ]

    @property
    def is_charge(self) -> bool:
        """判断是否为能量积攒招式"""
        return self == Move.YUN_QI


# 防御表：记录每种攻击可以被哪些防御抵挡
DEFENSE_TABLE = {
    Move.PA: {Move.PING_XING_FANG, Move.TOU_FANG},
    Move.SHENG_LONG_QUAN: {Move.PING_XING_FANG, Move.TOU_FANG},
    Move.JIU_YIN_BAI_GU_ZHAO: {Move.JIAO_CHA_FANG, Move.TOU_FANG},
    Move.TIAN_BENG_DI_LIE: {Move.TOU_FANG},
    Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO: set(),  # 终极攻击无法防御
}


def resolve_combat(move1: Move, move2: Move) -> Optional[int]:
    """判定一回合的胜负（纯函数，不处理能量与回合数）。

    Returns:
        获胜方ID（1/2）；返回 None 表示本回合无人获胜，游戏继续。
        注意：双方攻击能量相同、或双方同出终极攻击，都属于"本回合无胜负"，
        并不是终局平局；唯一的终局平局是达到最大回合数。
    """
    # 处理终极攻击
    if move1 == Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO:
        if move2 == Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO:
            return None  # 双方都用终极攻击，本回合无胜负
        return 1

    if move2 == Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO:
        return 2

    # 双方都攻击
    if move1.is_attack and move2.is_attack:
        if move1.energy_cost > move2.energy_cost:
            return 1
        elif move2.energy_cost > move1.energy_cost:
            return 2
        else:
            return None  # 能量相同，本回合无胜负

    # 只有玩家1攻击
    if move1.is_attack:
        if move2 in DEFENSE_TABLE.get(move1, set()):
            return None  # 被防御
        else:
            return 1

    # 只有玩家2攻击
    if move2.is_attack:
        if move1 in DEFENSE_TABLE.get(move2, set()):
            return None  # 被防御
        else:
            return 2

    # 双方都不攻击（防御或运气）
    return None


def resolve_turn(e1: int, e2: int, move1: Move, move2: Move, max_energy: int = 10):
    """计算一回合结束后的双方能量与胜负（纯函数，规则的唯一来源）。

    环境与精确求解器都调用本函数，避免两处规则实现不一致。

    Returns:
        (新的玩家1能量, 新的玩家2能量, 获胜方ID或None)
    """
    ne1 = e1 - move1.energy_cost
    ne2 = e2 - move2.energy_cost
    if move1 == Move.YUN_QI:
        ne1 = min(ne1 + 1, max_energy)
    if move2 == Move.YUN_QI:
        ne2 = min(ne2 + 1, max_energy)
    winner = resolve_combat(move1, move2)
    return ne1, ne2, winner


@dataclass
class GameState:
    """游戏状态类"""
    player1_energy: int = 0           # 玩家1能量
    player2_energy: int = 0           # 玩家2能量
    history: List[Tuple[Move, Move]] = None  # 历史招式记录
    is_terminal: bool = False         # 游戏是否结束
    winner: Optional[int] = None      # 获胜方（1/2/None）

    def __post_init__(self):
        """初始化后处理"""
        if self.history is None:
            self.history = []

    def copy(self) -> "GameState":
        """复制游戏状态"""
        return GameState(
            player1_energy=self.player1_energy,
            player2_energy=self.player2_energy,
            history=list(self.history) if self.history else [],
            is_terminal=self.is_terminal,
            winner=self.winner,
        )

    def get_valid_moves(self, player: int) -> List[Move]:
        """获取指定玩家的有效招式
        
        Args:
            player: 玩家ID（1或2）
            
        Returns:
            有效招式列表
        """
        energy = self.player1_energy if player == 1 else self.player2_energy
        valid = []
        for move in Move:
            if move.energy_cost <= energy:
                valid.append(move)
        return valid

    def to_observation(self, player: int) -> np.ndarray:
        """将游戏状态转换为神经网络输入
        
        Args:
            player: 观察视角的玩家ID（1或2）
            
        Returns:
            3维观察向量 [自身能量, 对手能量, 回合数]
        """
        if player == 1:
            my_energy = self.player1_energy
            opp_energy = self.player2_energy
        else:
            my_energy = self.player2_energy
            opp_energy = self.player1_energy

        # 计算当前回合数
        num_turns = len(self.history)
        
        # 直接使用数值，不使用one-hot
        # 输入维度：3维 [自身能量, 对手能量, 回合数]
        # 能量上限为 MAX_ENERGY=10，此前截断到 9 会使 9 点与 10 点能量无法区分。
        obs = np.array([
            min(my_energy, 10),   # 自身能量 (0-10)
            min(opp_energy, 10),  # 对手能量 (0-10)
            min(num_turns, 99)    # 回合数 (0-99)
        ], dtype=np.float32)
        
        return obs


class DaDaYunQiEnv:
    """大大运气游戏环境"""
    MAX_ENERGY = 10  # 最大能量
    MAX_TURNS = 100  # 最大回合数

    def __init__(self):
        """初始化游戏环境"""
        self.state = GameState()
        self.current_player = 1

    def reset(self) -> Tuple[np.ndarray, GameState]:
        """重置游戏状态
        
        Returns:
            (观察, 游戏状态)
        """
        self.state = GameState()
        self.current_player = 1
        return self.state.to_observation(1), self.state.copy()

    def get_valid_moves(self, player: int = None) -> List[Move]:
        """获取指定玩家的有效招式
        
        Args:
            player: 玩家ID（1或2），默认为当前玩家
            
        Returns:
            有效招式列表
        """
        if player is None:
            player = self.current_player
        return self.state.get_valid_moves(player)

    def get_valid_moves_mask(self, player: int = None) -> np.ndarray:
        """获取有效招式的掩码
        
        Args:
            player: 玩家ID（1或2），默认为当前玩家
            
        Returns:
            长度为招式数量的掩码数组，有效招式为1.0
        """
        if player is None:
            player = self.current_player
        valid = self.get_valid_moves(player)
        mask = np.zeros(len(Move), dtype=np.float32)
        for move in valid:
            mask[move] = 1.0
        return mask

    def step(self, move1: Move, move2: Move) -> Tuple[GameState, bool, Optional[int]]:
        """执行一步游戏
        
        Args:
            move1: 玩家1的招式
            move2: 玩家2的招式
            
        Returns:
            (新状态, 是否结束, 获胜方)
        """
        if self.state.is_terminal:
            raise ValueError("Game is already over")

        e1 = self.state.player1_energy
        e2 = self.state.player2_energy

        # 检查能量是否足够
        if move1.energy_cost > e1:
            self.state.is_terminal = True
            self.state.winner = 2
            return self.state.copy(), True, 2

        if move2.energy_cost > e2:
            self.state.is_terminal = True
            self.state.winner = 1
            return self.state.copy(), True, 1

        # 记录历史
        self.state.history.append((move1, move2))

        # 检查最大回合数
        if len(self.state.history) >= self.MAX_TURNS:
            self.state.is_terminal = True
            self.state.winner = None  # 平局
            return self.state.copy(), True, None

        # 消耗能量、积攒能量并判定胜负（规则的唯一来源，与精确求解器共用）
        ne1, ne2, result = resolve_turn(
            e1, e2, move1, move2, max_energy=self.MAX_ENERGY
        )
        self.state.player1_energy = ne1
        self.state.player2_energy = ne2

        if result is not None:
            self.state.is_terminal = True
            self.state.winner = result
            return self.state.copy(), True, result

        return self.state.copy(), False, None

    def simulate(self, move1: Move, move2: Move) -> Tuple[GameState, bool, Optional[int]]:
        """模拟一步游戏（不改变当前状态）
        
        Args:
            move1: 玩家1的招式
            move2: 玩家2的招式
            
        Returns:
            (模拟后的状态, 是否结束, 获胜方)
        """
        state_copy = self.state.copy()
        result_state, done, winner = self.step(move1, move2)
        self.state = state_copy
        return result_state, done, winner

    def get_state(self) -> GameState:
        """获取当前游戏状态"""
        return self.state.copy()

    def set_state(self, state: GameState):
        """设置游戏状态"""
        self.state = state.copy()

    def render(self):
        """渲染游戏状态"""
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
    """测试游戏功能"""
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
