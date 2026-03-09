# 大大运气 - 强化学习项目

【开发中，尚未实现。】

一个使用 AlphaZero 风格强化学习算法探索"大大运气"游戏最佳策略的项目。

## 项目简介

"大大运气"是一款回合制策略游戏，双方玩家同时选择招式，通过能量管理、攻击和防御来击败对手。本项目使用现代强化学习技术来探索游戏的最佳策略。

### 技术特点
- **AlphaZero 风格**：结合 MCTS（蒙特卡洛树搜索）和深度神经网络
- **同时出招**：支持双方同时选择动作的游戏机制
- **公平训练**：双方从各自视角学习，确保训练的公平性
- **动态奖励**：基于回合数的奖励机制，鼓励快速获胜
- **可视化分析**：提供策略热力图分析

## 游戏规则

### 招式系统
游戏共有9种招式，分为攻击、防御和能量积攒三类：

| 招式 | 能量消耗 | 类型 | 效果 |
|------|---------|------|------|
| 运气 | 0 | 能量积攒 | 增加1点能量 |
| 啪 | 1 | 攻击 | 基础攻击 |
| 升龙拳 | 2 | 攻击 | 中级攻击 |
| 平行防 | 0 | 防御 | 抵挡"啪"和"升龙拳" |
| 九阴白骨爪 | 3 | 攻击 | 高级攻击 |
| 交叉防 | 0 | 防御 | 抵挡"九阴白骨爪" |
| 天崩地裂 | 4 | 攻击 | 超级攻击 |
| 头防 | 1 | 防御 | 抵挡所有攻击 |
| 天崩地裂闪光波 | 6 | 攻击 | 终极攻击，无法防御 |

### 胜利条件
- 成功攻击对手且未被防御
- 对手能量不足使用招式
- 终极攻击直接获胜

### 能量系统
- 初始能量：0
- 最大能量：10
- 通过"运气"招式积攒能量
- 每次使用招式消耗对应能量

## 项目结构

```
ddyq/
├── game.py              # 游戏环境和规则
├── model.py             # 神经网络模型
├── mcts.py              # 蒙特卡洛树搜索
├── trainer.py           # 训练器
├── evaluator.py         # 评估器
├── play.py              # 人机对战
├── requirements.txt     # 依赖
├── rule.md              # 游戏规则
└── training_log.md      # 训练日志
```

## 快速开始

### 环境要求
- Python 3.8+
- PyTorch 1.7+
- NumPy
- Matplotlib (用于可视化)

### 安装依赖

```bash
# 创建并激活虚拟环境
conda create -n ddyq python=3.10
conda activate ddyq

# 安装依赖
pip install torch numpy matplotlib
```

### 训练模型

```bash
# 开始训练（100次迭代）
python trainer.py
```

训练过程会：
1. 生成自我博弈数据
2. 训练神经网络
3. 评估模型性能
4. 每10次迭代保存一个模型

### 评估模型

```bash
# 快速评估：演示一局游戏
python evaluator.py --quick

# 评估vs随机策略
python evaluator.py --vs-random

# 完整评估（包含策略分析）
python evaluator.py
```

### 人机对战

```bash
# 开始人机对战
python play.py
```

## 核心模块说明

### 1. 游戏环境 (game.py)
- `Move`：招式枚举，定义9种招式及其属性
- `GameState`：游戏状态类，记录能量、历史和胜负状态
- `DaDaYunQiEnv`：游戏环境，处理游戏逻辑和状态转换

### 2. 神经网络模型 (model.py)
- `ResNetBlock`：残差网络块
- `DaDaYunQiModel`：策略-价值网络，输入3维向量（自身能量、对手能量、回合数）
- 输出：招式概率分布和状态价值

### 3. MCTS (mcts.py)
- `MCTSNode`：MCTS节点类
- `MCTS`：蒙特卡洛树搜索算法
- `MCTSPlayer`：MCTS玩家，用于决策

### 4. 训练器 (trainer.py)
- 自我博弈数据生成
- 批量训练神经网络
- 模型评估和保存

### 5. 评估器 (evaluator.py)
- 模型vs随机策略评估
- 策略分析和热力图生成
- 游戏演示

### 6. 人机对战 (play.py)
- 人类玩家输入处理
- AI决策
- 游戏流程控制

## 技术细节

### 观察空间
- 维度：3维向量
- 内容：[自身能量, 对手能量, 回合数]
- 范围：能量(0-9)，回合数(0-99)

### 奖励函数
- 获胜：1.0 + (100 - 回合数)/100 （范围：1.0-2.0）
- 失败：-2.0 + 回合数/100 （范围：-2.0--1.0）
- 平局：-0.5

### MCTS参数
- 模拟次数：400
- 探索常数：1.0
- 温度参数：训练时2.0，评估时0.0

## 示例代码

### 1. 使用游戏环境

```python
from game import DaDaYunQiEnv, Move

# 创建环境
env = DaDaYunQiEnv()
obs, state = env.reset()

# 执行动作
env.step(Move.YUN_QI, Move.YUN_QI)  # 双方都选择运气
env.render()
```

### 2. 使用模型进行预测

```python
from model import DaDaYunQiModel
from game import DaDaYunQiEnv

# 加载模型
model = DaDaYunQiModel.load('checkpoints/model_iter10.pth')

# 获取动作概率
env = DaDaYunQiEnv()
obs = env.reset()[0]
mask = env.get_valid_moves_mask()
probs = model.get_action_probs(obs, mask)
print(probs)
```

### 3. 使用MCTS玩家

```python
from mcts import MCTSPlayer
from model import DaDaYunQiModel
from game import DaDaYunQiEnv

# 创建MCTS玩家
model = DaDaYunQiModel.load('checkpoints/model_iter10.pth')
player = MCTSPlayer(model, player_id=1, num_simulations=400, temp=0.0)

# 获取最佳动作
env = DaDaYunQiEnv()
state = env.reset()[1]
move, probs = player.get_best_action(state)
print(f"选择的招式: {move.name_cn}")
```

## 训练结果

训练过程中，模型会逐渐学习到：
- 何时积攒能量
- 何时使用攻击招式
- 何时使用防御招式
- 如何应对不同的对手策略

策略热力图会显示模型在不同能量状态下的决策偏好。

## 扩展建议

1. **增加网络容量**：增大隐藏层大小或残差块数量
2. **调整MCTS参数**：尝试不同的模拟次数和探索常数
3. **添加更多特征**：如历史动作序列
4. **实现更复杂的奖励函数**：考虑更多游戏因素
5. **添加对手多样化**：与不同策略的对手对战

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎提交Issue或联系项目维护者。
