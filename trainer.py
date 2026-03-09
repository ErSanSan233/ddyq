import os
import torch
import torch.optim as optim
import numpy as np
from collections import deque
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel
from mcts import MCTSPlayer


class Trainer:
    """训练器类"""
    def __init__(self, model, num_simulations=100, batch_size=32, lr=1e-3):
        """初始化训练器
        
        Args:
            model: 神经网络模型
            num_simulations: MCTS模拟次数
            batch_size: 批次大小
            lr: 学习率
        """
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.num_simulations = num_simulations
        self.batch_size = batch_size
        self.buffer = deque(maxlen=10000)  # 经验缓冲区
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def generate_self_play_data(self, num_games=10):
        """生成自我博弈数据
        
        Args:
            num_games: 生成的游戏数量
            
        Returns:
            生成的数据量
        """
        data = []
        
        for game_idx in range(num_games):
            env = DaDaYunQiEnv()
            obs, state = env.reset()
            game_data = []
            
            # 训练时使用更高的温度，增加探索，鼓励进攻
            player1 = MCTSPlayer(self.model, player_id=1, num_simulations=self.num_simulations, temp=2.0)
            player2 = MCTSPlayer(self.model, player_id=2, num_simulations=self.num_simulations, temp=2.0)
            
            done = False
            while not done:
                # 双方同时选择动作（同时出招游戏）
                # 玩家1从自己的视角观察
                obs1 = state.to_observation(1)
                # 玩家2从自己的视角观察
                obs2 = state.to_observation(2)
                
                move1, probs1 = player1.get_action(state)
                move2, probs2 = player2.get_action(state)
                
                # 记录双方的观察和动作（从各自视角训练）
                game_data.append((obs1, probs1))  # 玩家1的数据
                game_data.append((obs2, probs2))  # 玩家2的数据
                
                # 执行双方动作
                state, done, winner = env.step(move1, move2)
            
            # 计算基于回合数的奖励
            num_turns = len(state.history)
            max_turns = env.MAX_TURNS
            
            if winner == 1:
                # 获胜：回合数越少，奖励越高
                # 公式：1.0 + (max_turns - num_turns) / max_turns
                # 范围：[1.0, 2.0]
                value = 1.0 + (max_turns - num_turns) / max_turns
            elif winner == 2:
                # 失败：回合数越多（坚持越久），惩罚越低
                # 公式：-2.0 + num_turns / max_turns
                # 范围：[-2.0, -1.0]
                value = -2.0 + num_turns / max_turns
            else:
                # 平局
                value = -0.5
            
            # 为双方分配奖励
            # game_data格式: [(obs1, probs1), (obs2, probs2), (obs1, probs1), (obs2, probs2), ...]
            for i, (obs, probs) in enumerate(game_data):
                # 偶数索引是玩家1的数据，奇数索引是玩家2的数据
                if i % 2 == 0:
                    # 玩家1的视角
                    self.buffer.append((obs, probs, value))
                else:
                    # 玩家2的视角（奖励是玩家1的相反数）
                    self.buffer.append((obs, probs, -value))
            
            if (game_idx + 1) % 1 == 0:
                num_turns = len(state.history)
                print(f"生成游戏 {game_idx+1}/{num_games}, 获胜方: {winner}, 总回合数: {num_turns}")
        
        return len(self.buffer)

    def train_step(self):
        """训练一步
        
        Returns:
            训练信息
        """
        if len(self.buffer) < self.batch_size:
            return None
        
        # 随机采样批次
        batch = np.random.choice(len(self.buffer), self.batch_size, replace=False)
        batch_obs = []
        batch_probs = []
        batch_values = []
        
        for idx in batch:
            obs, probs, value = self.buffer[idx]
            batch_obs.append(obs)
            batch_probs.append(probs)
            batch_values.append(value)
        
        # 转换为张量
        batch_obs = torch.tensor(batch_obs, dtype=torch.float32).to(self.device)
        batch_probs = torch.tensor(batch_probs, dtype=torch.float32).to(self.device)
        batch_values = torch.tensor(batch_values, dtype=torch.float32).unsqueeze(1).to(self.device)
        
        # 训练模式
        self.model.train()
        policy_logits, values = self.model(batch_obs)
        
        # 计算损失
        policy_loss = -torch.mean(torch.sum(batch_probs * torch.log_softmax(policy_logits, dim=1), dim=1))
        value_loss = torch.mean((batch_values - values) ** 2)
        loss = policy_loss + value_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {"loss": loss.item(), "policy_loss": policy_loss.item(), "value_loss": value_loss.item()}

    def evaluate(self, num_games=5):
        """评估模型
        
        Args:
            num_games: 评估游戏数量
            
        Returns:
            胜率
        """
        env = DaDaYunQiEnv()
        wins = 0
        
        for _ in range(num_games):
            obs, state = env.reset()
            done = False
            
            while not done:
                # 玩家1使用模型
                player1 = MCTSPlayer(self.model, player_id=1, num_simulations=self.num_simulations, temp=0.0)
                move1, _ = player1.get_best_action(state)
                
                # 玩家2随机选择
                valid_moves = env.get_valid_moves(2)
                move2_idx = np.random.choice([m.value for m in valid_moves])
                move2 = Move(move2_idx)
                
                state, done, winner = env.step(move1, move2)
            
            if winner == 1:
                wins += 1
        
        return wins / num_games

    def save_checkpoint(self, path):
        """保存检查点
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load_checkpoint(self, path):
        """加载检查点
        
        Args:
            path: 检查点路径
        """
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


def train():
    """训练主函数"""
    model = DaDaYunQiModel()
    trainer = Trainer(model)
    
    print("开始训练...")
    
    for iteration in range(100):
        print(f"\n=== 迭代 {iteration+1} ===")
        
        print("1. 生成自我博弈数据...")
        data_size = trainer.generate_self_play_data(num_games=10)
        print(f"   数据缓冲区大小: {data_size}")
        
        print("2. 训练模型...")
        losses = []
        for step in range(100):
            loss_info = trainer.train_step()
            if loss_info:
                losses.append(loss_info["loss"])
                if (step + 1) % 20 == 0:
                    avg_loss = sum(losses[-20:]) / 20
                    print(f"   步骤 {step+1}/100, 平均损失: {avg_loss:.4f}")
        
        print("3. 评估模型...")
        win_rate = trainer.evaluate(num_games=5)
        print(f"   胜率: {win_rate:.2f}")
        
        # 每10次迭代保存一个模型
        if (iteration + 1) % 10 == 0:
            print("4. 保存模型...")
            checkpoint_path = f"checkpoints/model_iter{iteration+1}.pth"
            trainer.save_checkpoint(checkpoint_path)
            print(f"   模型已保存到: {checkpoint_path}")


if __name__ == "__main__":
    train()
