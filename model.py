import torch
import torch.nn as nn
import torch.nn.functional as F
from game import Move, DaDaYunQiEnv


class ResNetBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.bn2(self.fc2(x))
        x += residual
        x = F.relu(x)
        return x


class DaDaYunQiModel(nn.Module):
    def __init__(self, hidden_size=128, num_res_blocks=3):
        super().__init__()
        
        self.input_size = 20  # 10+10 energy encoding
        self.hidden_size = hidden_size
        self.num_actions = len(Move)
        
        self.input_layer = nn.Linear(self.input_size, hidden_size)
        self.bn_input = nn.BatchNorm1d(hidden_size)
        
        self.res_blocks = nn.ModuleList()
        for _ in range(num_res_blocks):
            self.res_blocks.append(ResNetBlock(hidden_size))
        
        self.policy_head = nn.Linear(hidden_size, self.num_actions)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = F.relu(self.bn_input(self.input_layer(x)))
        
        for block in self.res_blocks:
            x = block(x)
        
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        value = torch.tanh(value)
        
        return policy_logits, value

    def get_action_probs(self, observation, valid_moves_mask):
        self.eval()  # 确保在评估模式
        with torch.no_grad():
            x = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
            policy_logits, _ = self.forward(x)
            
            mask = torch.tensor(valid_moves_mask, dtype=torch.float32).unsqueeze(0)
            masked_logits = policy_logits + (1 - mask) * -1e10
            probs = F.softmax(masked_logits, dim=1).squeeze(0).numpy()
            
        return probs

    def get_value(self, observation):
        self.eval()  # 确保在评估模式
        with torch.no_grad():
            x = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
            _, value = self.forward(x)
            return value.item()

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, hidden_size=128, num_res_blocks=3):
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
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.model.to(device)

    def predict(self, observation, valid_moves_mask=None):
        if valid_moves_mask is None:
            env = DaDaYunQiEnv()
            valid_moves_mask = env.get_valid_moves_mask()
        
        return self.model.get_action_probs(observation, valid_moves_mask)

    def evaluate(self, observation):
        return self.model.get_value(observation)


def test_model():
    model = DaDaYunQiModel()
    env = DaDaYunQiEnv()
    
    obs, state = env.reset()
    print(f"初始状态观察: {obs}")
    
    valid_mask = env.get_valid_moves_mask()
    print(f"有效动作掩码: {valid_mask}")
    
    probs = model.get_action_probs(obs, valid_mask)
    print(f"动作概率: {probs}")
    print(f"动作概率和: {probs.sum():.4f}")
    
    value = model.get_value(obs)
    print(f"价值评估: {value:.4f}")
    
    print("\n测试模型前向传播...")
    batch_obs = torch.tensor([obs, obs], dtype=torch.float32)
    policy_logits, values = model(batch_obs)
    print(f"批量策略输出形状: {policy_logits.shape}")
    print(f"批量价值输出形状: {values.shape}")
    print(f"价值范围: {values.min().item():.4f} ~ {values.max().item():.4f}")


if __name__ == "__main__":
    test_model()
