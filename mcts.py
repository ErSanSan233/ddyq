"""MCTS 玩家（对照管线）。

注意：本实现沿用面向轮流行动博弈的 AlphaZero 写法——节点扩展时随机采样一个
对手动作并固定，回溯时逐层取负。在双方同时行动的博弈中，这不是纳什均衡求解器，
其结果不应被视为最优策略。项目的精确均衡解请见 solver.py。
"""

import math
import numpy as np
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel


class MCTSNode:
    """MCTS节点类"""
    def __init__(self, state, parent=None, prior=0):
        """初始化节点
        
        Args:
            state: 游戏状态
            parent: 父节点
            prior: 先验概率
        """
        self.state = state      # 游戏状态
        self.parent = parent    # 父节点
        self.children = {}      # 子节点字典
        self.N = 0              # 访问次数
        self.W = 0              # 总价值
        self.Q = 0              # 平均价值
        self.P = prior          # 先验概率

    def is_leaf(self):
        """判断是否为叶节点"""
        return len(self.children) == 0

    def is_terminal(self):
        """判断是否为终止状态"""
        return self.state.is_terminal

    def expand(self, action_probs, player_id=1):
        """扩展节点
        
        Args:
            action_probs: 动作概率分布
            player_id: 当前玩家ID
        """
        env = DaDaYunQiEnv()
        env.set_state(self.state)
        # 根据玩家ID获取有效动作
        valid_moves = env.get_valid_moves(player_id)
        
        for move in valid_moves:
            if move not in self.children:
                # 模拟时，对手动作也应该是有效的
                env.set_state(self.state)
                opponent_id = 2 if player_id == 1 else 1
                opponent_valid_moves = env.get_valid_moves(opponent_id)
                if opponent_valid_moves:
                    opponent_move_idx = np.random.choice([m.value for m in opponent_valid_moves])
                    opponent_move = Move(opponent_move_idx)
                else:
                    opponent_move = Move.YUN_QI
                
                next_state, done, winner = env.simulate(move, opponent_move)
                self.children[move] = MCTSNode(next_state, self, action_probs[move])

    def select(self, c_puct=1.0):
        """选择子节点
        
        Args:
            c_puct: 探索常数
            
        Returns:
            (最佳动作, 最佳子节点)
        """
        best_value = -float('inf')
        best_move = None
        best_child = None

        for move, child in self.children.items():
            if child.N == 0:
                u_value = float('inf')
            else:
                u_value = child.Q + c_puct * child.P * math.sqrt(self.N) / (1 + child.N)
            
            if u_value > best_value:
                best_value = u_value
                best_move = move
                best_child = child

        return best_move, best_child

    def backup(self, value):
        """回溯更新
        
        Args:
            value: 节点价值
        """
        self.N += 1
        self.W += value
        self.Q = self.W / self.N
        
        if self.parent:
            self.parent.backup(-value)  # 对手视角


class MCTS:
    """蒙特卡洛树搜索类"""
    def __init__(self, model, num_simulations=100, c_puct=1.0, temp=1.0):
        """初始化MCTS
        
        Args:
            model: 神经网络模型
            num_simulations: 模拟次数
            c_puct: 探索常数
            temp: 温度参数
        """
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temp = temp
        # 确保模型在评估模式
        self.model.eval()

    def search(self, root_state, player_id=1):
        """执行MCTS搜索
        
        Args:
            root_state: 根节点状态
            player_id: 当前玩家ID
            
        Returns:
            动作概率分布
        """
        root = MCTSNode(root_state)
        
        for _ in range(self.num_simulations):
            node = root
            
            # 选择阶段
            while not node.is_leaf() and not node.is_terminal():
                move, node = node.select(self.c_puct)
            
            # 扩展和评估阶段
            if not node.is_terminal():
                env = DaDaYunQiEnv()
                env.set_state(node.state)
                # 根据当前玩家选择观察视角
                obs = node.state.to_observation(player_id)
                valid_mask = env.get_valid_moves_mask(player_id)
                
                action_probs = self.model.get_action_probs(obs, valid_mask)
                node.expand(action_probs, player_id)
                
                value = self.model.get_value(obs)
                # 如果是玩家2，需要翻转价值
                if player_id == 2:
                    value = -value
            else:
                # 终止状态评估
                if node.state.winner == player_id:
                    value = 1.0
                elif node.state.winner is None:
                    value = 0.0
                else:
                    value = -1.0
            
            # 回溯阶段
            node.backup(value)
        
        return self._get_action_probs(root)

    def _get_action_probs(self, root):
        """获取动作概率
        
        Args:
            root: 根节点
            
        Returns:
            动作概率分布
        """
        action_counts = {}
        total = 0
        
        for move, child in root.children.items():
            action_counts[move] = child.N
            total += child.N
        
        if total == 0:
            # 没有子节点，返回均匀分布
            env = DaDaYunQiEnv()
            env.set_state(root.state)
            valid_moves = env.get_valid_moves()
            probs = np.zeros(len(Move))
            for move in valid_moves:
                probs[move] = 1.0 / len(valid_moves)
            return probs
        
        probs = np.zeros(len(Move))
        for move, count in action_counts.items():
            if self.temp == 0:
                # 贪婪策略
                if count == max(action_counts.values()):
                    probs[move] = 1.0
                else:
                    probs[move] = 0.0
            else:
                # 温度采样
                probs[move] = count ** (1 / self.temp)
        
        probs /= probs.sum()
        return probs


class MCTSPlayer:
    """MCTS玩家类"""
    def __init__(self, model, player_id=1, num_simulations=100, c_puct=1.0, temp=1.0):
        """初始化MCTS玩家
        
        Args:
            model: 神经网络模型
            player_id: 玩家ID
            num_simulations: 模拟次数
            c_puct: 探索常数
            temp: 温度参数
        """
        self.mcts = MCTS(model, num_simulations, c_puct, temp)
        self.player_id = player_id  # 1 或 2

    def get_action(self, state):
        """获取动作（用于训练）
        
        Args:
            state: 游戏状态
            
        Returns:
            (动作, 动作概率)
        """
        probs = self.mcts.search(state, self.player_id)
        valid_moves = [m for m in Move if probs[m] > 0]
        
        if not valid_moves:
            # 没有有效动作，随机选择
            env = DaDaYunQiEnv()
            env.set_state(state)
            valid_moves = env.get_valid_moves(self.player_id)
            move = np.random.choice(valid_moves)
        else:
            # 根据概率采样
            move = np.random.choice(len(Move), p=probs)
        
        return Move(move), probs

    def get_best_action(self, state):
        """获取最佳动作（用于评估）
        
        Args:
            state: 游戏状态
            
        Returns:
            (最佳动作, 动作概率)
        """
        # 使用贪婪策略
        original_temp = self.mcts.temp
        self.mcts.temp = 0
        probs = self.mcts.search(state, self.player_id)
        best_move = np.argmax(probs)
        self.mcts.temp = original_temp
        return Move(best_move), probs


def test_mcts():
    """测试MCTS功能"""
    model = DaDaYunQiModel()
    player = MCTSPlayer(model, num_simulations=50)
    
    env = DaDaYunQiEnv()
    obs, state = env.reset()
    
    print("=== 测试 MCTS 搜索 ===")
    print(f"初始状态: 玩家1能量={state.player1_energy}, 玩家2能量={state.player2_energy}")
    
    move, probs = player.get_action(state)
    print(f"MCTS 选择的动作: {move.name_cn}")
    print("动作概率:")
    for i, prob in enumerate(probs):
        if prob > 0:
            print(f"  {Move(i).name_cn}: {prob:.4f}")
    
    print("\n=== 测试多次搜索 ===")
    action_counts = {}
    for _ in range(10):
        move, _ = player.get_action(state)
        action_counts[move] = action_counts.get(move, 0) + 1
    
    print("动作分布:")
    total = sum(action_counts.values())
    for move, count in action_counts.items():
        print(f"  {move.name_cn}: {count}/{total} ({count/total:.2f})")


if __name__ == "__main__":
    test_mcts()
