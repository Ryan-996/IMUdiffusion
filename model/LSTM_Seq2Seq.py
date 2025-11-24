import torch
import torch.nn as nn

class Seq2SeqLSTM(nn.Module):
    def __init__(self, input_dim=117, hidden_dim=256, num_layers=2, dropout=0.1, proj_dim=128):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                               batch_first=True, dropout=dropout)
        self.decoder_input_proj = nn.Linear(input_dim, hidden_dim)  # 映射 decoder 输入到 hidden_dim
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, num_layers=num_layers,
                               batch_first=True, dropout=dropout)
        self.output_proj = nn.Sequential(  # 两层输出映射
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, input_dim)
        )

    def forward(self, x):
        # x: (B, T, C)
        _, (hidden, cell) = self.encoder(x)  # encoder final hidden/cell
        decoder_input = torch.zeros_like(x)  # shape (B, T, input_dim)
        decoder_input = self.decoder_input_proj(decoder_input)  # → (B, T, hidden_dim)
        decoder_out, _ = self.decoder(decoder_input, (hidden, cell))  # (B, T, H)
        output = self.output_proj(decoder_out)  # (B, T, input_dim)
        return output
