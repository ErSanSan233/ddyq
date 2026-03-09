import os
import numpy as np
import matplotlib.pyplot as plt

# 设置matplotlib支持中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel
from mcts import MCTSPlayer


class Evaluator:
    """评估器类"""
    def __init__(self, model_path):
        """初始化评估器
        
        Args:
            model_path: 模型路径
        """
        self.model = DaDaYunQiModel.load(model_path)
        self.env = DaDaYunQiEnv()

    def evaluate_vs_random(self, num_games=50):
        """评估模型 vs 随机策略
        
        Args:
            num_games: 评估游戏数量
            
        Returns:
            胜率
        """
        wins = 0
        
        for i in range(num_games):
            obs, state = self.env.reset()
            done = False
            
            while not done:
                # 模型作为玩家1
                player1 = MCTSPlayer(self.model, player_id=1, num_simulations=400, temp=0.0)
                move1, _ = player1.get_best_action(state)
                
                # 玩家2随机选择
                valid_moves = self.env.get_valid_moves(2)
                move2_idx = np.random.choice([m.value for m in valid_moves])
                move2 = Move(move2_idx)
                
                state, done, winner = self.env.step(move1, move2)
            
            if winner == 1:
                wins += 1
            
            if (i + 1) % 10 == 0:
                print(f"评估进度: {i+1}/{num_games}, 胜率: {wins/(i+1):.2f}")
        
        return wins / num_games

    def analyze_strategy(self):
        """分析模型策略
        
        Returns:
            策略映射
        """
        strategy_map = {}
        
        # 分析不同能量状态下的策略
        for my_energy in range(10):
            for opp_energy in range(10):
                state = GameState(player1_energy=my_energy, player2_energy=opp_energy)
                self.env.set_state(state)
                
                player = MCTSPlayer(self.model, player_id=1, num_simulations=400, temp=0.0)
                move, probs = player.get_best_action(state)
                
                strategy_map[(my_energy, opp_energy)] = move
        
        return strategy_map

    def visualize_strategy(self, strategy_map):
        """可视化策略
        
        Args:
            strategy_map: 策略映射
        """
        # 创建策略热力图
        heatmap = np.zeros((10, 10), dtype=int)
        move_names = {}
        move_to_name = {}
        
        for (my_e, opp_e), move in strategy_map.items():
            if move not in move_names:
                move_names[move] = len(move_names)
                move_to_name[move] = move.name_cn
            heatmap[my_e, opp_e] = move_names[move]
        
        # 使用更鲜明的颜色映射
        cmap = plt.cm.get_cmap('tab10', len(move_names))  # 使用tab10颜色映射，更鲜明
        
        # 绘制热力图
        plt.figure(figsize=(12, 10))
        im = plt.imshow(heatmap, cmap=cmap, interpolation='nearest')
        
        # 添加颜色条
        cbar = plt.colorbar(im, ticks=range(len(move_names)))
        cbar.set_ticklabels([move_to_name[move] for move in move_names.keys()])
        
        # 设置坐标轴
        plt.xticks(range(10), range(10))
        plt.yticks(range(10), range(10))
        plt.xlabel('对手能量')
        plt.ylabel('自身能量')
        plt.title('模型策略热力图')
        
        # 在每个格子中直接显示招式名
        for my_e in range(10):
            for opp_e in range(10):
                move = strategy_map.get((my_e, opp_e))
                if move:
                    plt.text(opp_e, my_e, move.name_cn, 
                            ha='center', va='center', 
                            color='white' if heatmap[my_e, opp_e] > len(move_names)/2 else 'black',
                            fontsize=8)
        
        # 添加图例
        handles = []
        labels = []
        for move, idx in move_names.items():
            handles.append(plt.Rectangle((0,0), 1, 1, color=cmap(idx)))
            labels.append(move.name_cn)
        plt.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.3, 1))
        
        plt.tight_layout()
        plt.savefig('strategy_heatmap.png', dpi=150, bbox_inches='tight')
        print("策略热力图已保存到: strategy_heatmap.png")

    def play_game(self):
        """演示游戏
        
        Returns:
            获胜方
        """
        obs, state = self.env.reset()
        self.env.render()
        
        done = False
        while not done:
            # 双方都使用模型
            player1 = MCTSPlayer(self.model, player_id=1, num_simulations=400, temp=0.0)
            player2 = MCTSPlayer(self.model, player_id=2, num_simulations=400, temp=0.0)
            
            move1, _ = player1.get_best_action(state)
            move2, _ = player2.get_best_action(state)
            
            state, done, winner = self.env.step(move1, move2)
            self.env.render()
        
        return winner


def main():
    """主函数"""
    import sys
    
    # 检查命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # 快速模式：只演示一局游戏
        if os.path.exists("checkpoints/model_iter100.pth"):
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
