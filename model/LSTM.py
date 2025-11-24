import torch
import torch.nn as nn


class LSTM_IMU(nn.Module):
    """
    基于 LSTM 的 IMU 序列建模网络。
    主要改动：将 LSTM 隐层维度与全连接投影层的隐层维度解耦，分别由
    lstm_hidden_dim 与 fc_hidden_dim 控制。
    """
    def __init__(
        self,
        input_dim: int = 117,
        lstm_hidden_dim: int = 256,   # 原 hidden_dim -> 专用于 LSTM
        fc_hidden_dim: int = 256,     # 新增：全连接/投影层的隐藏维度
        num_layers: int = 2,
        output_dim: int = 117,
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.fc_hidden_dim = fc_hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        # LSTM 编码器
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # 输出投影：先从 LSTM 维度升/降至 fc_hidden_dim，再映射到 output_dim
        self.output_proj = nn.Sequential(
            nn.Linear(lstm_hidden_dim, fc_hidden_dim),
            nn.ReLU(),
            nn.Linear(fc_hidden_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        参数
        ----
        x: (B, T, C)  输入 IMU 信号
        mask: (B, T, C) 可选的掩码矩阵，1/0 指示有效位置

        返回
        ----
        out: (B, T, output_dim)
        """
        if mask is not None:
            x = x * mask  # 应用掩码

        lstm_out, _ = self.lstm(x)          # (B, T, lstm_hidden_dim)
        out = self.output_proj(lstm_out)    # (B, T, output_dim)
        return out
