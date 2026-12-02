import torch
import torch.nn as nn

from world.dataset import N_FEATURES, N_TARGET

# Abbreviations used in this file:
#   fc  : field capacity (soil's upper water limit)
#   swc / swc_frac : soil water content fraction
#   gdd : Growing Degree Days (cumulative heat)
#   depletion_mm : water used up from the soil
# See sim/models.py for full definitions.


class WorldModelGRU(nn.Module):
    """The learned world model — a small recurrent neural network (GRU).

    What it does: given the recent history of (soil water, weather, irrigation),
    it predicts *next day's* soil water, depletion, stress, and biomass. It is
    trained on thousands of simulator transitions (supervised), so it learns the
    cause-and-effect dynamics of the farm without being given the physics formulas.

    A GRU is a type of RNN that keeps a hidden "memory" of the past as it reads
    each day's features, so it can use recent history (not just the current day)
    to predict the next day.

    Input:  [B, T, F]  (batch, timesteps/day-sequence, features)
    Output: [B, T, TGT] predicted next-day state per timestep.

    The "residual" trick below: for the monotonically-growing variable (biomass),
    the network predicts the *change* and adds it to the current biomass, instead
    of predicting the absolute value from scratch. That makes long rollouts stable.
    """

    def __init__(self, hidden_size=128, n_layers=2, dropout=0.0, n_features=None, n_target=None, residual=True):
        super().__init__()
        n_features = n_features or N_FEATURES
        n_target = n_target or N_TARGET
        self.n_target = n_target
        self.residual = residual
        # slow (monotonic growth) variables get a residual/skip connection;
        # fast (mean-reverting water) variables are predicted directly.
        # Targets: [swc_frac, depletion_mm, stress_factor, biomass_kg_ha]
        # Feature order: [swc, dep, gdd, stage, biomass, stress, weather..., action]
        # biomass target (idx 3) corresponds to feature idx 4.
        self.register_buffer("slow_mask", torch.zeros(n_target, dtype=torch.bool))
        self.slow_mask[3] = True  # biomass
        self.biomass_feat_idx = 4
        self.gru = nn.GRU(n_features, hidden_size, n_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, n_target)

    def forward(self, x):
        # x: [B, T, F]
        out, _ = self.gru(x)
        pred = self.fc(out)  # [B, T, TGT]
        if self.residual:
            # biomass residual: current biomass feature (idx 4) added to biomass target (idx 3)
            current_biomass = x[:, :, self.biomass_feat_idx]
            pred = pred.clone()
            pred[:, :, 3] = pred[:, :, 3] + current_biomass
        return pred

    def step(self, x_step, hidden=None):
        """Advance one timestep. x_step: [B, F]. Returns (pred [B, TGT], hidden)."""
        x_step = x_step.unsqueeze(1)  # [B, 1, F]
        out, hidden = self.gru(x_step, hidden)
        pred = self.fc(out[:, -1])  # [B, TGT]
        if self.residual:
            current_biomass = x_step[:, -1, self.biomass_feat_idx]
            pred = pred.clone()
            pred[:, 3] = pred[:, 3] + current_biomass
        return pred, hidden


def train_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0):
    model.train()
    total = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * yb.size(0)
        n += yb.size(0)
    return total / max(1, n)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
        total += loss.item() * yb.size(0)
        n += yb.size(0)
    return total / max(1, n)