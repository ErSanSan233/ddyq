import os
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel
from mcts import MCTSPlayer


class HumanPlayer:
    """人类玩家类"""
    def __init__(self):
        """初始化人类玩家"""
        pass

    def get_move(self, valid_moves):
        """获取人类玩家的动作
        
        Args:
            valid_moves: 有效招式列表
            
        Returns:
            选择的招式
        """
        while True:
            try:
                print("可选招式:")
                for i, move in enumerate(valid_moves):
                    print(f"  {i}: {move.name_cn} (消耗{move.energy_cost}能量)")
                choice = int(input("请输入招式编号: "))
                if 0 <= choice < len(valid_moves):
                    return valid_moves[choice]
                print("输入无效，请重新输入")
            except ValueError:
                print("输入无效，请输入数字")


class PlayGame:
    """游戏对战类"""
    def __init__(self, model_path=None):
        """初始化游戏
        
        Args:
            model_path: 模型路径
        """
        self.env = DaDaYunQiEnv()
        
        if model_path and os.path.exists(model_path):
            self.model = DaDaYunQiModel.load(model_path)
            self.ai_player = MCTSPlayer(self.model, player_id=2, num_simulations=400, temp=0.0)
            print(f"已加载模型: {model_path}")
        else:
            # 使用随机策略作为AI
            self.model = None
            self.ai_player = None
            print("未加载模型，使用随机策略")
        
        self.human_player = HumanPlayer()

    def print_moves(self, valid_moves):
        """打印有效招式
        
        Args:
            valid_moves: 有效招式列表
        """
        print("可选招式:")
        for i, move in enumerate(valid_moves):
            print(f"  {i}: {move.name_cn} (消耗{move.energy_cost}能量)")

    def get_human_move(self, valid_moves):
        """获取人类玩家的动作
        
        Args:
            valid_moves: 有效招式列表
            
        Returns:
            选择的招式
        """
        while True:
            try:
                choice = int(input("请输入招式编号: "))
                if 0 <= choice < len(valid_moves):
                    return valid_moves[choice]
                print("输入无效，请重新输入")
            except ValueError:
                print("输入无效，请输入数字")

    def play(self):
        """开始游戏"""
        obs, state = self.env.reset()
        
        print("=" * 50)
        print("大大运气 - 人机对战")
        print("=" * 50)
        print("你是玩家1，AI是玩家2")
        print("规则：双方同时出招，出招前看不到对方选择")
        print()
        
        self.env.render()
        
        done = False
        while not done:
            print(f"\n--- 回合 {len(state.history) + 1} ---")
            
            # 人类玩家选择招式
            print("【你的回合】")
            valid_moves = self.env.get_valid_moves(1)
            self.print_moves(valid_moves)
            human_move = self.get_human_move(valid_moves)
            print(f"你已选择招式（隐藏）")
            
            # AI选择招式
            print("\n【AI正在选择招式...】")
            if self.ai_player:
                ai_move, _ = self.ai_player.get_best_action(state)
            else:
                # 随机选择
                valid_moves_ai = self.env.get_valid_moves(2)
                ai_move = np.random.choice(valid_moves_ai)
            print(f"AI已选择招式（隐藏）")
            
            # 同时揭晓
            print("\n" + "=" * 30)
            print("🎲 双方同时出招！")
            print("=" * 30)
            print(f"你: {human_move.name_cn}")
            print(f"AI: {ai_move.name_cn}")
            
            # 执行回合
            state, done, winner = self.env.step(human_move, ai_move)
            self.env.render()
        
        print("=" * 50)
        if winner == 1:
            print("🎉 恭喜你赢了！")
        elif winner == 2:
            print("💔 AI赢了，再接再厉！")
        else:
            print("🤝 平局！")
        print("=" * 50)


def main():
    """主函数"""
    # 尝试加载最新的模型
    model_path = "checkpoints/model_iter10.pth"
    if not os.path.exists(model_path):
        model_path = None
    
    game = PlayGame(model_path)
    
    while True:
        game.play()
        play_again = input("是否再来一局? (y/n): ").lower()
        if play_again != 'y':
            print("再见！")
            break


if __name__ == "__main__":
    import numpy as np
    main()
