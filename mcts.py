import math
import numpy as np
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel


class MCTSNode:
    def __init__(self, state, parent=None, prior=0):
        self.state = state
        self.parent = parent
        self.children = {}
        self.N = 0  # 访问次数
        self.W = 0  # 总价值
        self.Q = 0  # 平均价值
        self.P = prior  # 先验概率

    def is_leaf(self):
        return len(self.children) == 0

    def is_terminal(self):
        return self.state.is_terminal

    def expand(self, action_probs):
        env = DaDaYunQiEnv()
        env.set_state(self.state)
        valid_moves = env.get_valid_moves()
        
        for move in valid_moves:
            if move not in self.children:
                next_state, done, winner = env.simulate(move, Move.YUN_QI)  # 临时模拟
                self.children[move] = MCTSNode(next_state, self, action_probs[move])

    def select(self, c_puct=1.0):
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
        self.N += 1
        self.W += value
        self.Q = self.W / self.N
        
        if self.parent:
            self.parent.backup(-value)  # 对手视角


class MCTS:
    def __init__(self, model, num_simulations=100, c_puct=1.0, temp=1.0):
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temp = temp
        # 确保模型在评估模式
        self.model.eval()

    def search(self, root_state, player_id=1):
        root = MCTSNode(root_state)
        
        for _ in range(self.num_simulations):
            node = root
            
            while not node.is_leaf() and not node.is_terminal():
                move, node = node.select(self.c_puct)
            
            if not node.is_terminal():
                env = DaDaYunQiEnv()
                env.set_state(node.state)
                # 根据当前玩家选择观察视角
                obs = node.state.to_observation(player_id)
                valid_mask = env.get_valid_moves_mask(player_id)
                
                action_probs = self.model.get_action_probs(obs, valid_mask)
                node.expand(action_probs)
                
                value = self.model.get_value(obs)
                # 如果是玩家2，需要翻转价值（因为模型是从玩家1视角训练的）
                if player_id == 2:
                    value = -value
            else:
                if node.state.winner == player_id:
                    value = 1.0
                elif node.state.winner is None:
                    value = 0.0
                else:
                    value = -1.0
            
            node.backup(value)
        
        return self._get_action_probs(root)

    def _get_action_probs(self, root):
        action_counts = {}
        total = 0
        
        for move, child in root.children.items():
            action_counts[move] = child.N
            total += child.N
        
        if total == 0:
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
                if count == max(action_counts.values()):
                    probs[move] = 1.0
                else:
                    probs[move] = 0.0
            else:
                probs[move] = count ** (1 / self.temp)
        
        probs /= probs.sum()
        return probs


class MCTSPlayer:
    def __init__(self, model, player_id=1, num_simulations=100, c_puct=1.0, temp=1.0):
        self.mcts = MCTS(model, num_simulations, c_puct, temp)
        self.player_id = player_id  # 1 或 2

    def get_action(self, state):
        probs = self.mcts.search(state, self.player_id)
        valid_moves = [m for m in Move if probs[m] > 0]
        
        if not valid_moves:
            env = DaDaYunQiEnv()
            env.set_state(state)
            valid_moves = env.get_valid_moves(self.player_id)
            move = np.random.choice(valid_moves)
        else:
            move = np.random.choice(len(Move), p=probs)
        
        return Move(move), probs

    def get_best_action(self, state):
        probs = self.mcts.search(state, self.player_id)
        best_move = np.argmax(probs)
        return Move(best_move), probs


def test_mcts():
    model = DaDaYunQiModel()
    player = MCTSPlayer(model, num_simulations=50)
    
    env = DaDaYunQiEnv()
    obs, state = env.reset()
    
    print("=== 测试 MCTS 搜索 ===")
    print(f"初始状态: 玩家1能量={state.player1_energy}, 玩家2能量={state.player2_energy}")
    
    move, probs = player.get_action(state)
    print(f"MCTS 选择的动作: {move.name_cn}")
    print(f"动作概率:")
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
