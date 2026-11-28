# 大大运气 — 同时行动随机博弈的精确求解

本项目求解双人同时出招游戏「大大运气」的最优策略。

当前版本的主线是**精确求解纳什均衡**，而不是用强化学习近似：
该游戏是一个二人零和、完全信息、双方同时行动的有限阶段随机博弈，
可以对每个状态解一个零和矩阵博弈，配合逆向归纳得到**精确的子博弈精炼纳什均衡**。
原先基于 MCTS + 神经网络的 AlphaZero 风格管线保留为对照实验。

## 结果摘要

> 原技术路线、路线切换的依据、全部代码改动与验证数据，见 **[DESIGN.md](DESIGN.md)**。

- 状态空间：能量 `(0..10, 0..10)` × 回合数 `0..100`，共 **12221** 个状态全部求解。
- 求解耗时：约 **14 秒**（矩阵博弈由 SciPy HiGHS 线性规划求解器计算）。
- 正确性验证（`python solver.py` 自动执行）：
  - 初始状态值 = 0（对称零和博弈的必然结果）；
  - 对称性 `V(t,e1,e2) = -V(t,e2,e1)`，最大偏差约 4.44e-16；
  - 双方同能量状态的值 = 0；
  - 「己方能量 ≥ 6 且对方能量 < 6」时终极攻击不可防御，值恰为 ±1；
  - 每个状态的策略都通过均衡不等式校验（行、列玩家 LP 独立求解并交叉验证）。
- 对局表现（400 局）：均衡策略对随机策略**胜率约 90%**，自对局平均收益接近 0。
  原神经网络模型（10 次迭代）对随机策略胜率约 56%。

## 游戏规则

详见 `rule.md`。9 种招式分为三类：运气（积攒能量）、攻击（啪 / 升龙拳 / 九阴白骨爪 /
天崩地裂 / 天崩地裂闪光波）、防御（平行防 / 交叉防 / 头防）。
双方每回合同时出招，能量与对手能量互相透明；出招所需能量超过当前能量直接判负。
双方同时攻击时，消耗能量更高者获胜；能量相同则**本回合无人获胜、游戏继续**
（不是终局平局）。唯一的终局平局是达到最大回合数 100。

### 收益约定（重要）

求解采用原始零和收益：**胜 +1，负 -1，平局 0**。

原实现曾使用「平局双方各扣 0.5」与「按回合数缩放的胜负奖励」，这里予以修正，原因：

1. 平局双方各扣 0.5 不是零和，无法用极小极大值定义「最优策略」；
2. 胜负奖励范围为 [1,2] / [-2,-1]，超出神经网络价值头 `tanh` 的 [-1,1] 输出范围，
   价值损失在数学上无法收敛到目标；
3. 回合数缩放会改变博弈本身，「完美策略」应对原始博弈定义。

## 方法

### 形式化

游戏建模为二人零和同时行动随机博弈（stochastic game / Markov game）。
状态 `s = (t, e1, e2)`，其中 `t` 为已进行回合数，`e1/e2` 为双方能量。
在每个状态，双方合法动作由各自能量决定，该状态的阶段博弈是一个零和矩阵博弈。

值函数满足 Shapley 算子不动点方程：

```
V_t(s) = val_{a1,a2} [ r(s,a1,a2) + V_{t+1}(s') ]
```

其中 `val(·)` 是矩阵博弈的值。从最后一阶段 `t = 100`（平局，值 0）向前逆向归纳，
每层对每个状态构造支付矩阵并解零和矩阵博弈，即得精确均衡
（Shapley, 1953；Kearns, Mansour & Singh, 2000；Filar & Vrieze, 1997）。

若相邻两层值函数完全相同，则递推已达不动点，更早阶段的值与均衡策略与该层一致，
可安全复用（恒等推导，非近似）。本游戏在阶段 37 达到不动点。

### 矩阵博弈求解（`matrix_game.py`）

零和矩阵博弈的行、列玩家问题互为线性规划对偶
（von Neumann, 1928；Raghavan, 1994）。实现直接采用标准策略形式：

- 行玩家：对变量 `(p, v)` 最大化 `v`，约束为 `p @ A >= v`、`sum(p) = 1`、`p >= 0`；
- 列玩家：对变量 `(q, w)` 最小化 `w`，约束为 `A @ q <= w`、`sum(q) = 1`、`q >= 0`。

两个 LP 分别由 `scipy.optimize.linprog(method="highs")` 独立求解。
所得两个博弈值应一致，并额外验证 `(p @ A).min() >= v`、
`(A @ q).max() <= v` 与 `p @ A @ q = v`。这里的「精确」指博弈论意义上的
均衡解，而非符号或任意精度算术；实际计算使用双精度浮点并设置数值容差。
求解器用石头剪刀布、匹配硬币、优势策略矩阵及随机矩阵做了自测。

### 关于「最优」的含义

- 均衡策略一般是**混合策略**，必须按概率分布采样出招，取最大概率的确定招式会被利用。
- 博弈值唯一，但**均衡策略可以不唯一**。在必胜状态中，凡是不导致失败的动作都同为最优，
  求解器返回其中一个顶点解（可能表现为「必胜时继续运气」）。
  这不影响策略的最优性；若希望「同等最优下尽快结束」，需要额外引入次级目标，属于后续改进。

## 项目结构

```
ddyq/
├── game.py                 # 游戏规则与环境；resolve_turn 为规则的唯一来源（纯函数）
├── matrix_game.py          # 零和矩阵博弈 LP 求解（SciPy HiGHS，含自测）
├── solver.py               # 通用同时行动博弈接口 + 逆向归纳精确求解器 + 对局评估
├── equilibrium.pkl         # 精确解：全部状态的值与双方均衡混合策略
├── equilibrium_summary.json# 求解与评估结果摘要
├── equilibrium_heatmap.png # 均衡策略热力图（各状态最可能招式）
├── model.py                # 神经网络模型（对照管线）
├── mcts.py                 # MCTS（对照管线，非均衡求解器）
├── trainer.py              # 自我博弈训练（对照管线，奖励已修正为零和）
├── evaluator.py            # 评估：--equilibrium 精确策略；神经网络模型评估与可视化
├── play.py                 # 人机对战（默认使用精确均衡策略）
├── rule.md                 # 游戏规则
├── DESIGN.md               # 技术路线、设计决策与全部改动记录
├── training_log.md         # 训练与研发日志（只续写）
└── requirements.txt        # numpy / scipy / torch / matplotlib
```

## 使用

环境：项目独立的 conda 环境 `ddyq`（Python 3.10，numpy / scipy / torch / matplotlib）。
精确求解依赖 numpy 与 scipy；已在 SciPy 1.15.3 上验证。

```bash
# 1. 精确求解 + 正确性验证 + 对局评估（约 14 秒，生成 equilibrium.pkl 等）
python solver.py

# 2. 矩阵博弈求解器自测
python matrix_game.py

# 3. 评估精确均衡策略并生成热力图
python evaluator.py --equilibrium

# 4. 人机对战（AI 默认使用精确均衡策略）
python play.py

# 5. 对照：神经网络模型评估（默认 checkpoints/model_iter100.pth）
python evaluator.py --vs-random --model checkpoints/model_iter100.pth
python trainer.py   # 重新训练神经网络（对照实验，非主线）
```

## 接入其他游戏（通用性）

求解器与具体规则解耦。只要新游戏满足「二人零和、同时行动、有限阶段」，
实现 `solver.FiniteHorizonSimultaneousGame` 接口
（状态枚举、合法动作、联合转移、终局收益），
即可用同一个 `solve_finite_horizon` 求出精确均衡，无需修改求解器。
大大运气通过 `DaDaYunQiGame` 适配，规则计算复用 `game.resolve_turn`，保证规则只有一个来源。

## 参考文献

1. **von Neumann, J.** Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100: 295–320, 1928.
   （极小极大定理，零和矩阵博弈值的理论基础。）
2. **Shapley, L. S.** Stochastic Games. *Proceedings of the National Academy of Sciences*, 39(10): 1095–1100, 1953.
   DOI: 10.1073/pnas.39.10.1095.
   （随机博弈模型与「每状态一个矩阵博弈」的值迭代范式。）
3. **Filar, J., & Vrieze, K.** *Competitive Markov Decision Processes*. Springer, 1997.
   ISBN 0-387-94805-8.（二人零和随机博弈的系统理论。）
4. **Raghavan, T. E. S.** Zero-sum two-person games. In *Handbook of Game Theory with Economic Applications*,
   Vol. 2, Ch. 20, pp. 735–768. Elsevier, 1994. DOI: 10.1016/S1574-0005(05)80052-9.
   （零和矩阵博弈与线性规划对偶的标准综述。）
5. **Littman, M. L.** Markov games as a framework for multi-agent reinforcement learning.
   In *Machine Learning Proceedings 1994*, pp. 157–163. Morgan Kaufmann.
   DOI: 10.1016/B978-1-55860-321-4.50027-1.（Markov game 框架与 minimax-Q。）
6. **Kearns, M., Mansour, Y., & Singh, S.** Fast Planning in Stochastic Games. In *UAI 2000*.
   arXiv:1301.3867.（有限阶段随机博弈的逆向归纳精确求解。）
7. **Hansen, K. A., Koucký, M., Lauritzen, N., Miltersen, P. B., & Tsigaridas, E. P.**
   Exact algorithms for solving stochastic games. In *STOC 2011*, pp. 205–214.
   DOI: 10.1145/1993636.1993665.（贴现随机博弈的精确算法与值的无理性。）
8. **Silver, D., et al.** Mastering Chess and Shogi by Self-Play with a General Reinforcement
   Learning Algorithm. arXiv:1712.01815, 2017；期刊版见 *Science*, 362(6419): 1140–1144, 2018.
   DOI: 10.1126/science.aar6404.（AlphaZero，本文对照管线的来源。）

说明：AlphaZero 面向二人零和、**轮流行动**的完全信息博弈，其搜索并不输出纳什均衡，
也不带可利用度（exploitability）证书；把它直接套用到同时行动博弈属于近似启发式。
这正是本项目改用精确求解的原因。若未来状态空间大到无法枚举，
可考虑 Double Oracle（McMahan, Gordon & Blum, ICML 2003）或在树节点解矩阵博弈的
同时行动搜索，但需明确报告近似误差。

## 局限与后续方向

- 多重均衡下的「最快获胜」次级目标未实现（不影响最优性）。
- MCTS + 神经网络管线保留作对照，未按同时行动博弈重构；其自我博弈结果不应被视为均衡。
- 评估目前以随机策略与自对局为主，可补充对神经网络策略、人类策略的更多对照实验。
