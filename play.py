import os
from game import Move, DaDaYunQiEnv
from model import DaDaYunQiModel
from mcts import MCTSPlayer


class HumanVsAI:
    def __init__(self, model_path="checkpoints/model_iter10.pth"):
        if os.path.exists(model_path):
            self.model = DaDaYunQiModel.load(model_path)
            print(f"已加载模型: {model_path}")
        else:
            print(f"模型文件不存在，使用随机策略")
            self.model = DaDaYunQiModel()
        
        # 创建AI玩家（玩家2）
        self.ai_player = MCTSPlayer(self.model, player_id=2, num_simulations=100, temp=0)
        self.env = DaDaYunQiEnv()

    def print_moves(self, valid_moves):
        print("\n可选招式:")
        for i, move in enumerate(Move):
            if move in valid_moves:
                print(f"  {i}: {move.name_cn} (消耗{move.energy_cost}能量)")

    def get_human_move(self, valid_moves):
        while True:
            try:
                choice = input("请输入招式编号: ").strip()
                move_idx = int(choice)
                move = Move(move_idx)
                
                if move not in valid_moves:
                    print(f"能量不足，无法使用 {move.name_cn}")
                    continue
                
                return move
            except (ValueError, IndexError):
                print("无效输入，请重新输入")

    def play(self):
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
            
            # 你选择招式
            print("【你的回合】")
            valid_moves = self.env.get_valid_moves(1)
            self.print_moves(valid_moves)
            human_move = self.get_human_move(valid_moves)
            print(f"你已选择招式（隐藏）")
            
            # AI选择招式
            print("\n【AI正在选择招式...】")
            ai_move, _ = self.ai_player.get_best_action(state)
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
        
        # 游戏结束
        print("\n" + "=" * 50)
        if winner == 1:
            print("🎉 恭喜你赢了！")
        elif winner == 2:
            print("😔 AI赢了，再接再厉！")
        else:
            print("🤝 平局！")
        print("=" * 50)


def main():
    game = HumanVsAI()
    game.play()
    
    # 询问是否再来一局
    while True:
        again = input("\n是否再来一局? (y/n): ").strip().lower()
        if again == "y":
            main()
            break
        elif again == "n":
            print("再见！")
            break
        else:
            print("无效输入")


if __name__ == "__main__":
    main()
