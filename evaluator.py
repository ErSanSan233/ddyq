import os
import numpy as np
import matplotlib.pyplot as plt

# 设置matplotlib支持中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
from game import Move, DaDaYunQiEnv, GameState
from model import DaDaYunQiModel
from mcts import MCTSPlayer
from solver import (
    DaDaYunQiGame,
    Solution,
    EquilibriumPolicy,
    RandomPolicy,
    evaluate as evaluate_policies,
    ENERGY_LIMIT,
)

DEFAULT_MODEL_PATH = "checkpoints/model_iter100.pth"
EQUILIBRIUM_PATH = "equilibrium.pkl"


# 格子内空间有限的招式使用短标签，图例仍给出全称
SHORT_NAMES = {
    Move.TIAN_BENG_DI_LIE_SHAN_GUANG_BO: "闪光波",
}


def visualize_strategy(strategy_map, title='模型策略热力图', filename='strategy_heatmap.png'):
    """把 (自身能量, 对手能量) -> 招式 的映射绘制成热力图。

    能量范围根据 strategy_map 的键自动确定，因此同时适用于
    神经网络策略与精确均衡策略（后者为各状态最可能的招式）。
    图例给出招式全称；格子内使用短标签，"闪光波"即"天崩地裂闪光波"。
    """
    max_energy = max(max(my_e, opp_e) for my_e, opp_e in strategy_map)
    size = max_energy + 1

    # 为出现的招式分配稳定编号（按招式枚举值排序，保证颜色可复现）
    moves = sorted(set(strategy_map.values()), key=lambda m: int(m))
    move_index = {move: i for i, move in enumerate(moves)}
    n_moves = len(moves)

    heatmap = np.zeros((size, size), dtype=int)
    for (my_e, opp_e), move in strategy_map.items():
        heatmap[my_e, opp_e] = move_index[move]

    cmap = plt.colormaps['tab10'].resampled(max(n_moves, 1))
    norm = plt.Normalize(vmin=-0.5, vmax=n_moves - 0.5)

    plt.figure(figsize=(11, 9))
    plt.imshow(heatmap, cmap=cmap, norm=norm, interpolation='nearest')

    plt.xticks(range(size), range(size))
    plt.yticks(range(size), range(size))
    plt.xlabel('对手能量')
    plt.ylabel('自身能量')
    plt.title(title)

    for (my_e, opp_e), move in strategy_map.items():
        if move is None:
            continue  # 注意：运气对应的枚举值为 0，不能用 if move 判断
        rgba = cmap(move_index[move])
        luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        plt.text(opp_e, my_e, SHORT_NAMES.get(move, move.name_cn),
                 ha='center', va='center',
                 color='black' if luminance > 0.6 else 'white',
                 fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(move_index[m])) for m in moves]
    labels = [m.name_cn for m in moves]
    plt.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1), title='招式')

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"策略热力图已保存到: {filename}")


class Evaluator:
    """基于神经网络模型 + MCTS 的评估器（近似方法，作为精确解的对照）。"""

    def __init__(self, model_path):
        self.model = DaDaYunQiModel.load(model_path)
        self.env = DaDaYunQiEnv()

    def evaluate_vs_random(self, num_games=50):
        """评估模型 vs 随机策略，返回胜率。"""
        wins = 0

        for i in range(num_games):
            obs, state = self.env.reset()
            done = False

            while not done:
                player1 = MCTSPlayer(self.model, player_id=1, num_simulations=400, temp=0.0)
                move1, _ = player1.get_best_action(state)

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
        """分析模型在能量 0-9 范围内的最可能招式（MCTS 决策，计算量较大）。"""
        strategy_map = {}

        for my_energy in range(10):
            for opp_energy in range(10):
                state = GameState(player1_energy=my_energy, player2_energy=opp_energy)
                self.env.set_state(state)

                player = MCTSPlayer(self.model, player_id=1, num_simulations=400, temp=0.0)
                move, probs = player.get_best_action(state)

                strategy_map[(my_energy, opp_energy)] = move

        return strategy_map

    def play_game(self):
        """用模型自我对局演示一局。"""
        obs, state = self.env.reset()
        self.env.render()

        done = False
        while not done:
            player1 = MCTSPlayer(self.model, player_id=1, num_simulations=400, temp=0.0)
            player2 = MCTSPlayer(self.model, player_id=2, num_simulations=400, temp=0.0)

            move1, _ = player1.get_best_action(state)
            move2, _ = player2.get_best_action(state)

            state, done, winner = self.env.step(move1, move2)
            self.env.render()

        return winner


def equilibrium_mode(num_games=200):
    """精确均衡策略的评估：正确性摘要、对随机胜率、策略热力图。"""
    if not os.path.exists(EQUILIBRIUM_PATH):
        print(f"未找到 {EQUILIBRIUM_PATH}，请先运行 python solver.py 生成精确解")
        return

    game = DaDaYunQiGame()
    sol = Solution.load(EQUILIBRIUM_PATH)

    print("=== 精确纳什均衡解 ===")
    print(f"状态数: {len(sol.values)}")
    print(f"初始状态值（对称博弈应为 0）: {sol.initial_value:.8f}")
    if sol.stationary_from is not None:
        print(f"值函数自阶段 {sol.stationary_from} 起达到平稳")

    eq1 = EquilibriumPolicy(sol, 1)
    rand2 = RandomPolicy(game, 2)
    stats = evaluate_policies(game, eq1, rand2, num_games=num_games, seed=42)
    print(f"精确策略 vs 随机策略（{num_games} 局）: {stats}")

    self_play = evaluate_policies(game, eq1, EquilibriumPolicy(sol, 2), num_games=num_games, seed=43)
    print(f"精确策略自对局（{num_games} 局，平均收益应接近 0）: {self_play}")

    # 均衡通常是混合策略，热力图显示每个状态概率最大的招式
    strategy_map = {}
    for my_e in range(ENERGY_LIMIT + 1):
        for opp_e in range(ENERGY_LIMIT + 1):
            pol = sol.policies[(0, my_e, opp_e)]
            best = int(np.argmax(pol.probs1))
            strategy_map[(my_e, opp_e)] = pol.actions1[best]

    visualize_strategy(
        strategy_map,
        title='精确均衡策略：各状态最可能招式（玩家1，t=0）',
        filename='equilibrium_heatmap.png',
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="大大运气：模型与精确均衡策略评估")
    parser.add_argument("--quick", action="store_true", help="用神经网络模型演示一局")
    parser.add_argument("--vs-random", action="store_true", help="仅评估神经网络模型对随机策略的胜率")
    parser.add_argument("--equilibrium", action="store_true", help="评估精确纳什均衡策略")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help=f"神经网络模型路径（默认 {DEFAULT_MODEL_PATH}）")
    parser.add_argument("--games", type=int, default=50, help="评估对局数（默认 50）")
    args = parser.parse_args()

    if args.equilibrium:
        equilibrium_mode(num_games=max(args.games, 50))
        return

    if not os.path.exists(args.model):
        print(f"模型文件 {args.model} 不存在。可先用 python solver.py 生成精确解，"
              f"再以 --equilibrium 评估；或用 --model 指定其他模型文件。")
        return

    evaluator = Evaluator(args.model)

    if args.quick:
        print("=== 快速评估：演示一局游戏 ===")
        winner = evaluator.play_game()
        print(f"游戏结束，获胜方: {winner}")
        return

    if args.vs_random:
        print("=== 评估模型 vs 随机策略 ===")
        win_rate = evaluator.evaluate_vs_random(num_games=args.games)
        print(f"vs 随机策略胜率: {win_rate:.2f}")
        return

    print("=== 评估模型 ===")
    win_rate = evaluator.evaluate_vs_random(num_games=args.games)
    print(f"vs 随机策略胜率: {win_rate:.2f}")

    print("\n=== 分析策略 ===")
    strategy_map = evaluator.analyze_strategy()
    visualize_strategy(strategy_map)

    print("\n=== 演示游戏 ===")
    winner = evaluator.play_game()
    print(f"游戏结束，获胜方: {winner}")


if __name__ == "__main__":
    main()
