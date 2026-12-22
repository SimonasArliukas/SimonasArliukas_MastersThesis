# In this script I define the volatility forecasters. The model does not predict the volatility
# directly. It predicts the difference between the future volatility and the EWMA anchor.

import copy

import numpy as np
import torch
import torch.nn as nn

# These are the shapes of a network that was built next to the forecasters in the first runs, even
# though its output was never used. Its random numbers are still drawn first, so every seed starts
# from the same weights and the results in the tables stay exactly the same.
_DRAWN_FIRST = [(32, 1, 5), (32,), (32, 32, 5), (32,), (32, 32, 5), (32,), (16, 32, 5), (16,),
                (32, 16, 5), (32,), (1, 32, 5), (1,)]


class LearnedPositionalEncoding(nn.Module):

  def __init__(self, max_len: int, d_model: int):
    super().__init__()
    self.pos_embedding = nn.Embedding(max_len, d_model)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
    return x + self.pos_embedding(positions)


class GRUPredictor(nn.Module):

  def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
    super().__init__()
    self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers,
                      batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
    self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
                              nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

  def forward(self, seq: torch.Tensor) -> torch.Tensor:
    out, _ = self.gru(seq)
    return self.head(out[:, -1, :])


class LSTMPredictor(nn.Module):

  def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
    super().__init__()
    self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers,
                        batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
    self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
                              nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

  def forward(self, seq: torch.Tensor) -> torch.Tensor:
    out, _ = self.lstm(seq)
    return self.head(out[:, -1, :])


class TransformerPredictor(nn.Module):

  def __init__(self, input_dim: int, d_model: int, nhead: int, dim_feedforward: int, num_layers: int,
               max_seq_len: int, dropout: float):
    super().__init__()
    self.in_proj = nn.Linear(input_dim, d_model)
    self.pos_encoder = LearnedPositionalEncoding(max_seq_len, d_model)
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
        dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
    self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    self.norm = nn.LayerNorm(d_model)
    self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                              nn.Dropout(dropout), nn.Linear(d_model // 2, 1))

  def forward(self, seq: torch.Tensor) -> torch.Tensor:
    x = self.pos_encoder(self.in_proj(seq))
    mask = nn.Transformer.generate_square_subsequent_mask(seq.size(1), device=seq.device)
    out = self.norm(self.transformer(x, mask=mask, is_causal=True))
    return self.head(out[:, -1, :])


class VolForecaster(nn.Module):

  def __init__(self, backbone: str, n_channels: int, hidden_dim: int, num_layers: int, nhead: int,
               dropout: float, max_seq_len: int):
    super().__init__()
    for shape in _DRAWN_FIRST:
      torch.empty(shape).uniform_()
    if backbone == "gru":
      self.predictor = GRUPredictor(n_channels, hidden_dim, num_layers, dropout)
    elif backbone == "lstm":
      self.predictor = LSTMPredictor(n_channels, hidden_dim, num_layers, dropout)
    elif backbone == "transformer":
      self.predictor = TransformerPredictor(n_channels, hidden_dim, nhead, hidden_dim * 2, num_layers,
                                            max_seq_len, dropout)
    else:
      raise ValueError(f"Unknown backbone: {backbone}")

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.predictor(x)


# QLIKE loss (equation 20): when the predicted volatility is way lower than the real volatility, the
# loss is way higher. In turn, missing high volatility is more costly.
def qlike_loss(pred_norm: torch.Tensor, target_norm: torch.Tensor, delta_std: float) -> torch.Tensor:
  two_e = torch.clamp(2.0 * delta_std * (target_norm - pred_norm), max=10.0)
  return torch.mean(torch.exp(two_e) - two_e - 1.0)


@torch.no_grad()
def mean_loss(model, loader, delta_std: float, zero_pred: bool = False) -> float:
  model.predictor.eval()
  total = 0.0
  for x, y, _ in loader:
    pred = torch.zeros_like(y) if zero_pred else model(x)
    total += qlike_loss(pred, y, delta_std).item() * y.size(0)
  return total / loader.n_samples


# The model is checked on the validation set twice per epoch and the best weights are kept.
def train(model, train_loader, select_loaders: dict, epochs: int, lr: float, weight_decay: float,
          delta_std: float, evals_per_epoch: int = 2) -> float:
  optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=lr, weight_decay=weight_decay)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
  anchor_loss = {k: mean_loss(model, l, delta_std, zero_pred=True) for k, l in select_loaders.items()}
  n_steps = len(train_loader)
  check_steps = {round(n_steps * (i + 1) / evals_per_epoch) for i in range(evals_per_epoch)}
  best_score, best_state = float("inf"), None
  for _ in range(epochs):
    model.predictor.train()
    for step, (x, y, _) in enumerate(train_loader, start=1):
      optimizer.zero_grad()
      loss = qlike_loss(model(x), y, delta_std)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
      optimizer.step()
      if step in check_steps:
        score = float(np.mean([mean_loss(model, l, delta_std) / anchor_loss[k] for k, l in select_loaders.items()]))
        if score < best_score:
          best_score, best_state = score, copy.deepcopy(model.predictor.state_dict())
        model.predictor.train()
    scheduler.step()
  model.predictor.load_state_dict(best_state)
  return best_score


@torch.no_grad()
def predict(model, loader, delta_std: float) -> np.ndarray:
  model.eval()
  return np.concatenate([(base + model(x) * delta_std).numpy().ravel() for x, _, base in loader])
