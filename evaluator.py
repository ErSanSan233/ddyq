import os
import numpy as np
import matplotlib.pyplot as plt
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel
from mcts import MCTSPlayer


class Evaluator:
    def __init__(self, model_path):
        self.model = DaDaYunQiModel.load(model_path)
        self.player = MCTSPlayer(self.model, player_id=1, num_simulations=100, temp=0)

    def evaluate_vs_random(self, num_games=100):
        total_wins = 0
        total_games = num_games
        
        for game_idx in range(num_games):
            env = DaDaYunQiEnv()
            obs, state = env.reset()
            
            player1 = MCTSPlayer(self.model, player_id=1, num_simulations=100, temp=0)
            
            done = False
            while not done:
                # AI选择动作
                move1, _ = player1.get_best_action(state)
                
                # 随机选择动作
                valid_moves = env.get_valid_moves(2)
                move2 = Move(np.random.choice(valid_moves))
                
                # 同时执行
                state, done, winner = env.step(move1, move2)
            
            if winner == 1:
                total_wins += 1
        
        win_rate = total_wins / total_games
        return win_rate

    def evaluate_vs_opponent(self, opponent_model_path, num_games=50):
        opponent_model = DaDaYunQiModel.load(opponent_model_path)
        player1 = MCTSPlayer(self.model, player_id=1, num_simulations=100, temp=0)
        player2 = MCTSPlayer(opponent_model, player_id=2, num_simulations=100, temp=0)
        
        total_wins = 0
        total_games = num_games
        
        for game_idx in range(num_games):
            env = DaDaYunQiEnv()
            obs, state = env.reset()
            
            done = False
            while not done:
                # 双方同时选择动作
                move1, _ = player1.get_best_action(state)
                move2, _ = player2.get_best_action(state)
                
                # 同时执行
                state, done, winner = env.step(move1, move2)
            
            if winner == 1:
                total_wins += 1
        
        win_rate = total_wins / total_games
        return win_rate

    def analyze_strategy(self, energy_range=range(0, 7)):
        strategy_map = {}
        
        for my_energy in energy_range:
            for opp_energy in energy_range:
                state = GameState(player1_energy=my_energy, player2_energy=opp_energy)
                env = DaDaYunQiEnv()
                env.set_state(state)
                
                valid_moves = env.get_valid_moves(1)
                if not valid_moves:
                    continue
                
                move, probs = self.player.get_best_action(state)
                strategy_map[(my_energy, opp_energy)] = (move, probs)
        
        return strategy_map

    def visualize_strategy(self, strategy_map):
        energy_range = sorted({k[0] for k in strategy_map.keys()})
        n = len(energy_range)
        
        plt.figure(figsize=(12, 10))
        
        for i, my_energy in enumerate(energy_range):
            for j, opp_energy in enumerate(energy_range):
                key = (my_energy, opp_energy)
                if key in strategy_map:
                    move, probs = strategy_map[key]
                    move_name = move.name_cn
                    
                    plt.subplot(n, n, i * n + j + 1)
                    plt.title(f"我={my_energy}, 对手={opp_energy}")
                    plt.xticks(rotation=45)
                    
                    valid_moves = [m for m in Move if probs[m] > 0]
                    valid_probs = [probs[m] for m in valid_moves]
                    move_names = [m.name_cn for m in valid_moves]
                    
                    plt.bar(move_names, valid_probs)
                    plt.tight_layout()
        
        plt.savefig("strategy_heatmap.png")
        print("策略可视化已保存到 strategy_heatmap.png")

    def play_game(self, verbose=True, opponent_model_path=None):
        env = DaDaYunQiEnv()
        obs, state = env.reset()
        
        # 创建玩家1（使用当前模型）
        player1 = MCTSPlayer(self.model, player_id=1, num_simulations=100, temp=0)
        
        # 创建玩家2（使用对手模型或相同模型）
        if opponent_model_path:
            opponent_model = DaDaYunQiModel.load(opponent_model_path)
            player2 = MCTSPlayer(opponent_model, player_id=2, num_simulations=100, temp=0)
        else:
            player2 = MCTSPlayer(self.model, player_id=2, num_simulations=100, temp=0)
        
        if verbose:
            env.render()
        
        done = False
        while not done:
            # 玩家1行动
            move1, _ = player1.get_best_action(state)
            
            # 玩家2行动
            move2, _ = player2.get_best_action(state)
            
            # 同时执行
            state, done, winner = env.step(move1, move2)
            
            if verbose:
                env.render()
        
        return winner


def visualize_training_history(history_file="training_history.txt"):
    if not os.path.exists(history_file):
        print(f"历史文件 {history_file} 不存在")
        return
    
    iterations = []
    win_rates = []
    losses = []
    
    with open(history_file, 'r') as f:
        for line in f:
            if line.startswith("Iteration"):
                parts = line.strip().split(',')
                iteration = int(parts[0].split(':')[1])
                win_rate = float(parts[1].split(':')[1])
                loss = float(parts[2].split(':')[1])
                
                iterations.append(iteration)
                win_rates.append(win_rate)
                losses.append(loss)
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(iterations, win_rates, 'o-')
    plt.title('Win Rate vs Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Win Rate')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(iterations, losses, 'o-')
    plt.title('Loss vs Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("training_history.png")
    print("训练历史可视化已保存到 training_history.png")


def main():
    import sys
    
    # 检查命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # 快速模式：只演示一局游戏
        if os.path.exists("checkpoints/model_iter10.pth"):
            evaluator = Evaluator("checkpoints/model_iter10.pth")
            print("=== 快速评估：演示一局游戏 ===")
            winner = evaluator.play_game()
            print(f"游戏结束，获胜方: {winner}")
        else:
            print("模型文件不存在，请先训练模型")
        return
    
    if len(sys.argv) > 1 and sys.argv[1] == "--vs-random":
        # 只评估vs随机策略
        if os.path.exists("checkpoints/model_iter10.pth"):
            evaluator = Evaluator("checkpoints/model_iter10.pth")
            print("=== 评估模型 vs 随机策略 ===")
            win_rate = evaluator.evaluate_vs_random(num_games=50)
            print(f"vs 随机策略胜率: {win_rate:.2f}")
        else:
            print("模型文件不存在，请先训练模型")
        return
    
    # 完整评估模式
    if os.path.exists("checkpoints/model_iter10.pth"):
        evaluator = Evaluator("checkpoints/model_iter10.pth")
        
        print("=== 评估模型 ===")
        win_rate = evaluator.evaluate_vs_random(num_games=50)
        print(f"vs 随机策略胜率: {win_rate:.2f}")
        
        print("\n=== 分析策略 ===")
        strategy_map = evaluator.analyze_strategy()
        evaluator.visualize_strategy(strategy_map)
        
        print("\n=== 演示游戏 ===")
        winner = evaluator.play_game()
        print(f"游戏结束，获胜方: {winner}")
    else:
        print("模型文件不存在，请先训练模型")


if __name__ == "__main__":
    main()
