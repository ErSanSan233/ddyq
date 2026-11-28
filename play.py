import os
import numpy as np

from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel
from mcts import MCTSPlayer
from solver import Solution

EQUILIBRIUM_PATH = "equilibrium.pkl"
DEFAULT_MODEL_PATH = "checkpoints/model_iter100.pth"


class HumanPlayer:
    """人类玩家：从合法招式中选择。"""

    def get_move(self, valid_moves):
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
    """人机对战：AI 优先使用精确纳什均衡策略，其次神经网络模型，最后随机策略。"""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, equilibrium_path=EQUILIBRIUM_PATH):
        self.env = DaDaYunQiEnv()
        self.solution = None
        self.model = None
        self.ai_player = None
        self.rng = np.random.default_rng()

        if os.path.exists(equilibrium_path):
            # 精确均衡策略：玩家2 在各状态按均衡混合分布采样
            self.solution = Solution.load(equilibrium_path)
            print(f"已加载精确纳什均衡策略: {equilibrium_path}")
            print("（均衡是混合策略，AI 将按各状态的概率分布采样出招）")
        elif model_path and os.path.exists(model_path):
            self.model = DaDaYunQiModel.load(model_path)
            self.ai_player = MCTSPlayer(self.model, player_id=2, num_simulations=400, temp=0.0)
            print(f"已加载神经网络模型: {model_path}")
        else:
            print("未找到均衡解或神经网络模型，AI 使用随机策略")

        self.human_player = HumanPlayer()

    def _ai_move(self, state: GameState) -> Move:
        if self.solution is not None:
            s = (len(state.history), state.player1_energy, state.player2_energy)
            pol = self.solution.policies[s]
            idx = int(self.rng.choice(len(pol.actions2), p=pol.probs2))
            return pol.actions2[idx]
        if self.ai_player is not None:
            move, _ = self.ai_player.get_best_action(state)
            return move
        valid_moves_ai = self.env.get_valid_moves(2)
        return valid_moves_ai[int(self.rng.integers(len(valid_moves_ai)))]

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

            print("【你的回合】")
            valid_moves = self.env.get_valid_moves(1)
            human_move = self.human_player.get_move(valid_moves)
            print("你已选择招式（隐藏）")

            print("\n【AI正在选择招式...】")
            ai_move = self._ai_move(state)
            print("AI已选择招式（隐藏）")

            print("\n" + "=" * 30)
            print("双方同时出招！")
            print("=" * 30)
            print(f"你: {human_move.name_cn}")
            print(f"AI: {ai_move.name_cn}")

            state, done, winner = self.env.step(human_move, ai_move)
            self.env.render()

        print("=" * 50)
        if winner == 1:
            print("恭喜你赢了！")
        elif winner == 2:
            print("AI赢了，再接再厉！")
        else:
            print("平局！")
        print("=" * 50)


def main():
    game = PlayGame()

    while True:
        game.play()
        play_again = input("是否再来一局? (y/n): ").lower()
        if play_again != 'y':
            print("再见！")
            break


if __name__ == "__main__":
    main()
