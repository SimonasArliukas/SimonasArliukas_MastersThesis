# In this script I define the neural networks: the GRU, LSTM and Transformer forecasters and the
# causal convolutional network that is used as the NN moving average.

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedPositionalEncoding(nn.Module):

  def __init__(self, max_len: int, d_model: int):
    super().__init__()
    self.pos_embedding = nn.Embedding(max_len, d_model)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    seq_len = x.size(1)
    positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
    return x + self.pos_embedding(positions)


class GRUPredictor(nn.Module):

  def __init__(
      self,
      input_dim: int = 2,
      hidden_dim: int = 64,
      num_layers: int = 2,
      dropout: float = 0.1,
  ):
    super().__init__()
    self.gru = nn.GRU(
        input_size=input_dim,
        hidden_size=hidden_dim,
        num_layers=num_layers,
        batch_first=True,
        dropout=dropout if num_layers > 1 else 0.0,
    )
    self.head = nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, 1),
    )

  def forward(self, seq: torch.Tensor) -> torch.Tensor:
    out, _ = self.gru(seq)
    return self.head(out[:, -1, :])


class LSTMPredictor(nn.Module):

  def __init__(
      self,
      input_dim: int = 2,
      hidden_dim: int = 64,
      num_layers: int = 2,
      dropout: float = 0.1,
  ):
    super().__init__()
    self.lstm = nn.LSTM(
        input_size=input_dim,
        hidden_size=hidden_dim,
        num_layers=num_layers,
        batch_first=True,
        dropout=dropout if num_layers > 1 else 0.0,
    )
    self.head = nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, 1),
    )

  def forward(self, seq: torch.Tensor) -> torch.Tensor:
    out, _ = self.lstm(seq)
    return self.head(out[:, -1, :])


# The Transformer uses a causal mask, so every day in the window can only look at the previous days.
class TransformerPredictor(nn.Module):

  def __init__(
      self,
      input_dim: int = 2,
      d_model: int = 64,
      nhead: int = 4,
      dim_feedforward: int = 128,
      num_layers: int = 3,
      max_seq_len: int = 100,
      dropout: float = 0.1,
  ):
    super().__init__()
    self.in_proj = nn.Linear(input_dim, d_model)
    self.pos_encoder = LearnedPositionalEncoding(max_seq_len, d_model)

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    self.transformer = nn.TransformerEncoder(
        encoder_layer,
        num_layers=num_layers,
        enable_nested_tensor=False,
    )
    self.norm = nn.LayerNorm(d_model)
    self.head = nn.Sequential(
        nn.Linear(d_model, d_model // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model // 2, 1),
    )

  def forward(self, seq: torch.Tensor) -> torch.Tensor:
    seq_len = seq.size(1)
    x_proj = self.in_proj(seq)
    x_pos = self.pos_encoder(x_proj)

    causal_mask = nn.Transformer.generate_square_subsequent_mask(
        seq_len, device=seq.device
    )
    out = self.transformer(x_pos, mask=causal_mask, is_causal=True)
    out = self.norm(out)
    return self.head(out[:, -1, :])


class CausalConv1d(nn.Module):

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size: int,
      dilation: int = 1,
  ):
    super().__init__()
    self.padding = (kernel_size - 1) * dilation
    self.conv = nn.Conv1d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        dilation=dilation,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_padded = F.pad(x, (self.padding, 0))
    return self.conv(x_padded)


# The dilated 1-D convolutions use only current and past observations, which ensures that the filter
# is causal.
class NNSmoothing(nn.Module):

  def __init__(
      self,
      hidden_dim: int = 32,
      kernel_size: int = 5,
      dilations: tuple[int, ...] = (1, 2, 4, 8),
      in_channels: int = 1,
  ):
    super().__init__()
    encoder_layers = []
    for i, dilation in enumerate(dilations):
      out_channels = hidden_dim if i < len(dilations) - 1 else hidden_dim // 2
      encoder_layers.append(
          CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
      )
      encoder_layers.append(nn.GELU())
      in_channels = out_channels
    self.encoder = nn.Sequential(*encoder_layers)

    self.decoder = nn.Sequential(
        CausalConv1d(hidden_dim // 2, hidden_dim, kernel_size=kernel_size),
        nn.GELU(),
        CausalConv1d(hidden_dim, 1, kernel_size=kernel_size),
    )

    encoder_rf = (kernel_size - 1) * sum(dilations)
    decoder_rf = (kernel_size - 1) * 2
    self.receptive_field = 1 + encoder_rf + decoder_rf

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_transposed = x.transpose(1, 2)
    latent = self.encoder(x_transposed)
    reconstructed = self.decoder(latent)
    return reconstructed.transpose(1, 2)


# The price loss (equation 19) is the Huber loss plus a sign penalty and a variance penalty. The
# variance penalty is needed because otherwise the model may converge to a safe prediction, for
# example always predicting no change.
def _predictor_loss(pred_delta_norm, target_delta_norm, lambda_var: float = 0.05):
  loss_reg = F.huber_loss(pred_delta_norm, target_delta_norm)
  sign_penalty = torch.mean(torch.relu(-pred_delta_norm * target_delta_norm))
  var_penalty = (pred_delta_norm.std() - target_delta_norm.std()) ** 2
  return loss_reg + 0.15 * sign_penalty + lambda_var * var_penalty


BACKBONE_CONFIGS = {
    "transformer": dict(
        hidden_dim=32, num_layers=2, nhead=1, dropout=0.1,
        lr=5e-4, forecaster_epochs=25,
    ),
    "gru": dict(
        hidden_dim=32, num_layers=1, nhead=1, dropout=0.1,
        lr=2e-3, forecaster_epochs=40,
    ),
    "lstm": dict(
        hidden_dim=16, num_layers=1, nhead=1, dropout=0.1,
        lr=2e-3, forecaster_epochs=60,
    ),
}
