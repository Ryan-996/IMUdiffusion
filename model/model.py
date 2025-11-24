import torch
import torch.nn as nn
from typing import List, Optional

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 使用 register_buffer，随模块移动到正确 device/dtype
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return x + self.pe[:, :x.size(1)].to(dtype=x.dtype)

class IMUEncoderBlock(nn.Module):
    def __init__(self, input_dim: int, model_dim: int, nhead: int, num_layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)
        self.pos_enc = PositionalEncoding(model_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=nhead, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C_imu)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        return x

class AttentionFusion(nn.Module):
    """将 13 个 IMU 的时序表征按注意力在 IMU 维度进行融合。

    超参数：
      - model_dim: 特征维度
      - imu_count: IMU 数
      - num_heads: 多头注意力头数（需整除 model_dim）
      - attn_dropout: 注意力 dropout
    """
    def __init__(self, model_dim: int, imu_count: int, num_heads: int = 4, attn_dropout: float = 0.0):
        super().__init__()
        assert model_dim % num_heads == 0, "model_dim 必须能被 num_heads 整除"
        self.imu_count = imu_count
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout

        # 可学习 query：在 (T) 维度上共享，在 IMU 维度上做注意力
        self.query = nn.Parameter(torch.randn(1, 1, model_dim))  # (1, 1, D)
        self.attention = nn.MultiheadAttention(embed_dim=model_dim, num_heads=num_heads, dropout=attn_dropout, batch_first=True)

    def forward(self, encoded_list: List[torch.Tensor]) -> torch.Tensor:
        # encoded_list: list of (B, T, D)
        x = torch.stack(encoded_list, dim=2)  # (B, T, N, D)
        B, T, N, D = x.shape
        assert N == self.imu_count and D == self.model_dim
        x = x.view(B * T, N, D)  # (B*T, N, D)
        query = self.query.expand(B * T, -1, -1)
        attn_output, _ = self.attention(query, x, x)  # (B*T, 1, D)
        attn_output = attn_output.view(B, T, D)
        return attn_output

class DiffusionTransformer(nn.Module):
    def __init__(self,
                 input_dim: int = 117,
                 imu_count: int = 13,
                 imu_channels: int = 9,
                 model_dim: int = 128,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 # 新增可配置超参数：
                 fusion_heads: int = 4,
                 fusion_attn_dropout: float = 0.0,
                 hidden_dim: int = 256):
        super().__init__()
        self.imu_count = imu_count
        self.imu_channels = imu_channels
        self.model_dim = model_dim

        # 13 个 IMU 的独立编码器（共享结构、各自权重）
        self.imu_encoders = nn.ModuleList([
            IMUEncoderBlock(input_dim=imu_channels, model_dim=model_dim,
                            nhead=nhead, num_layers=num_layers, dropout=dropout)
            for _ in range(imu_count)
        ])

        # 可配置的注意力融合层
        self.fusion = AttentionFusion(model_dim=model_dim, imu_count=imu_count,
                                      num_heads=fusion_heads, attn_dropout=fusion_attn_dropout)

        # 输出投影，hidden_dim 作为可传入参数（修复原脚本未定义 hidden_dim 的问题）
        self.output_proj = nn.Sequential(
            nn.Linear(model_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C=imu_count*imu_channels)
        B, T, C = x.shape
        assert C == self.imu_count * self.imu_channels, f"输入通道数不匹配: {C} != {self.imu_count * self.imu_channels}"
        imu_split = x.view(B, T, self.imu_count, self.imu_channels)

        imu_encoded: List[torch.Tensor] = []
        for i in range(self.imu_count):
            imu_input = imu_split[:, :, i, :]  # (B, T, 9)
            enc = self.imu_encoders[i](imu_input)  # (B, T, D)
            imu_encoded.append(enc)

        fused = self.fusion(imu_encoded)  # (B, T, D)
        output = self.output_proj(fused)  # (B, T, C)
        return output

if __name__ == "__main__":
    # 简单自测（debug）
    B, T, C = 2, 32, 117
    x = torch.randn(B, T, C)
    model = DiffusionTransformer(input_dim=C,
                                 imu_count=13,
                                 imu_channels=9,
                                 model_dim=128,
                                 nhead=4,
                                 num_layers=2,
                                 dropout=0.1,
                                 fusion_heads=8,
                                 fusion_attn_dropout=0.1,
                                 hidden_dim=256)
    y = model(x)
    assert y.shape == (B, T, C)
    print("✅ forward 通过，输出形状:", y.shape)
