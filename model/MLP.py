import torch
import torch.nn as nn


class MLP_IMU(nn.Module):
    def __init__(
        self,
        input_dim: int = 117,
        hidden_dims: list[int] = [512, 256, 128],
        output_dim: int = 117,
        dropout: float = 0.1,
        head_dim: int | None = None,   # ← 新增：输出头的“prev_dim”，独立于主干
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # ---------- 主干 MLP ----------
        mlp_layers = []
        prev_dim_body = input_dim
        for h_dim in hidden_dims:
            mlp_layers.append(nn.Linear(prev_dim_body, h_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            prev_dim_body = h_dim
        self.mlp = nn.Sequential(*mlp_layers)

        # ---------- 输出头（与主干的 prev_dim 解耦） ----------
        # 若未显式给定 head_dim，则默认与主干末层一致，兼容旧用法
        prev_dim_head = head_dim if head_dim is not None else prev_dim_body
        self.output_proj = nn.Sequential(
            nn.Linear(prev_dim_body, prev_dim_head),
            nn.ReLU(),
            nn.Linear(prev_dim_head, output_dim),
            nn.ReLU()
        )

    def forward(self, x, mask=None):
        """
        x: (B, T, C)
        mask: (B, T, C)  0=mask, 1=keep（可选）
        """
        B, T, C = x.shape
        if mask is not None:
            x = x * mask

        x = x.view(B * T, C)
        x = self.mlp(x)
        out = self.output_proj(x)
        out = out.view(B, T, self.output_dim)
        return out
