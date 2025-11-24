import torch
import torch.nn as nn


class Transformer_IMU(nn.Module):
    def __init__(
        self,
        input_dim: int = 117,
        model_dim: int = 256,
        num_layers: int = 2,
        output_dim: int = 117,
        dropout: float = 0.1,
        nhead: int = 4,
        linear_dim: int = 512,          # 默认：较宽的中间层，利于表达能力
        dim_feedforward: int = 1024,    # 默认：常见的 Transformer FFN 维度
        max_len: int = 256
    ):
        super().__init__()

        if linear_dim is None:
            linear_dim = model_dim
        if dim_feedforward is None:
            dim_feedforward = 4 * model_dim

        self.max_len = max_len

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, linear_dim),
            nn.ReLU(),
            nn.Linear(linear_dim, model_dim)
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, self.max_len, model_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Sequential(
            nn.Linear(model_dim, linear_dim),
            nn.ReLU(),
            nn.Linear(linear_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.size()
        if T > self.max_len:
            raise ValueError(f"Sequence length T={T} exceeds max_len={self.max_len}")

        if mask is not None:
            x = x * mask

        x = self.input_proj(x)
        x = x + self.pos_embedding[:, :T, :]
        x = self.transformer(x)
        out = self.output_proj(x)
        return out
