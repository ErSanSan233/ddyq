import torch
import torch.nn as nn
import torch.nn.functional as F
from game import Move, DaDaYunQiEnv


class ResNetBlock(nn.Module):
    """残差网络块"""
    def __init__(self, hidden_size):
        """初始化残差块
        
        Args:
            hidden_size: 隐藏层大小
        """
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)

    def forward(self, x):
        """前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        residual = x
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.bn2(self.fc2(x))
        x += residual
        x = F.relu(x)
        return x


class DaDaYunQiModel(nn.Module):
    """大大运气游戏的策略-价值网络"""
    def __init__(self, hidden_size=128, num_res_blocks=3):
        """初始化网络
        
        Args:
            hidden_size: 隐藏层大小
            num_res_blocks: 残差块数量
        """
        super().__init__()
        
        self.input_size = 3  # 自身能量 + 对手能量 + 回合数 = 3
        self.hidden_size = hidden_size
        self.num_actions = len(Move)
        
        # 输入层
        self.input_layer = nn.Linear(self.input_size, hidden_size)
        self.bn_input = nn.BatchNorm1d(hidden_size)
        
        # 残差块
        self.res_blocks = nn.ModuleList()
        for _ in range(num_res_blocks):
            self.res_blocks.append(ResNetBlock(hidden_size))
        
        # 策略头（输出招式概率）
        self.policy_head = nn.Linear(hidden_size, self.num_actions)
        # 价值头（输出状态价值）
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """前向传播
        
        Args:
            x: 输入张量 (batch_size, input_size)
            
        Returns:
            (策略logits, 价值)
        """
        x = F.relu(self.bn_input(self.input_layer(x)))
        
        for block in self.res_blocks:
            x = block(x)
        
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        value = torch.tanh(value)  # 价值范围 [-1, 1]
        
        return policy_logits, value

    def get_action_probs(self, observation, valid_moves_mask):
        """获取动作概率
        
        Args:
            observation: 观察向量
            valid_moves_mask: 有效招式掩码
            
        Returns:
            动作概率分布
        """
        self.eval()  # 确保在评估模式
        with torch.no_grad():
            # 获取模型所在设备
            device = next(self.parameters()).device
            x = torch.tensor(observation, dtype=torch.float32).unsqueeze(0).to(device)
            policy_logits, _ = self.forward(x)
            
            mask = torch.tensor(valid_moves_mask, dtype=torch.float32).unsqueeze(0).to(device)
            masked_logits = policy_logits + (1 - mask) * -1e10  # 无效动作概率设为极小值
            probs = F.softmax(masked_logits, dim=1).squeeze(0).cpu().numpy()
            
        return probs

    def get_value(self, observation):
        """获取状态价值
        
        Args:
            observation: 观察向量
            
        Returns:
            状态价值
        """
        self.eval()  # 确保在评估模式
        with torch.no_grad():
            # 获取模型所在设备
            device = next(self.parameters()).device
            x = torch.tensor(observation, dtype=torch.float32).unsqueeze(0).to(device)
            _, value = self.forward(x)
            return value.item()

    def save(self, path):
        """保存模型
        
        Args:
            path: 保存路径
        """
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, hidden_size=128, num_res_blocks=3):
        """加载模型
        
        Args:
            path: 模型路径
            hidden_size: 隐藏层大小
            num_res_blocks: 残差块数量
            
        Returns:
            加载后的模型
        """
        model = cls(hidden_size, num_res_blocks)
        checkpoint = torch.load(path)
        # 支持两种格式：直接保存的 state_dict 或包含 model_state_dict 的检查点
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        return model


class ModelWrapper:
    """模型包装器，方便外部调用"""
    def __init__(self, model, device="cpu"):
        """初始化包装器
        
        Args:
            model: 模型实例
            device: 设备（"cpu"或"cuda"）
        """
        self.model = model
        self.device = device
        self.model.to(device)

    def predict(self, observation, valid_moves_mask=None):
        """预测动作概率
        
        Args:
            observation: 观察向量
            valid_moves_mask: 有效招式掩码
            
        Returns:
            动作概率分布
        """
        if valid_moves_mask is None:
            env = DaDaYunQiEnv()
            valid_moves_mask = env.get_valid_moves_mask()
        
        return self.model.get_action_probs(observation, valid_moves_mask)
