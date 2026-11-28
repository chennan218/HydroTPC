"""GraphGPS-representation anchor with a HydroTPC-informed structural residual."""

from dataclasses import dataclass

import torch
from torch import nn

REPRESENTATION_CAP = 0.25
GATE_CEILING = 0.52
CONFIDENCE_FLOOR = 0.15
CONFIDENCE_POWER = 1.35


class FeatureBranch(nn.Module):
    """Keep GraphGPS exact at zero residual and learn only a bounded correction.

    The correction sees both frozen representations and both frozen logits.  Its
    strength decreases as the GraphGPS decision moves away from its source-only
    threshold, protecting confident GraphGPS decisions during transfer.
    """

    def __init__(self, hidden, graphgps_head):
        super().__init__()
        self.graphgps_head = graphgps_head
        for parameter in self.graphgps_head.parameters():
            parameter.requires_grad_(False)
        self.graphgps_head.eval()
        self.norm_hydro = nn.LayerNorm(hidden, elementwise_affine=False)
        self.norm_gps = nn.LayerNorm(2 * hidden, elementwise_affine=False)
        self.residual = nn.Sequential(
            nn.Linear(3 * hidden + 2, hidden), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(hidden, 2 * hidden))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @staticmethod
    def confidence(graphgps_logit, threshold):
        threshold = torch.as_tensor(threshold, dtype=graphgps_logit.dtype,
                                    device=graphgps_logit.device)
        return torch.tanh((graphgps_logit - threshold).abs())

    def train(self, mode=True):
        super().train(mode)
        self.graphgps_head.eval()
        return self

    def forward(self, hydro, gps, hydro_logit, graphgps_logit, threshold, enabled=True):
        if not enabled:
            return graphgps_logit
        frozen_logits = torch.stack((hydro_logit, graphgps_logit), dim=-1).tanh()
        fused = torch.cat([self.norm_hydro(hydro), self.norm_gps(gps), frozen_logits], dim=-1)
        confidence = self.confidence(graphgps_logit, threshold)
        local_gate = GATE_CEILING * (
            CONFIDENCE_FLOOR + (1.0 - CONFIDENCE_FLOOR)
            * (1.0 - confidence).pow(CONFIDENCE_POWER))
        correction = local_gate[:, None] * REPRESENTATION_CAP * torch.tanh(self.residual(fused))
        updated = gps + correction
        # Express the new readout as a delta around the archived logit.  This
        # preserves the exact archived GraphGPS value even if its original
        # forward evaluated the same head in differently sized micro-batches.
        base_replay = self.graphgps_head(gps).squeeze(-1)
        changed_replay = self.graphgps_head(updated).squeeze(-1)
        return graphgps_logit + (changed_replay - base_replay)


@dataclass
class Features:
    hydro: torch.Tensor
    gps: torch.Tensor
    original_hydro: torch.Tensor
    original_gps: torch.Tensor


def capture_head(model, prepared):
    before_head = []

    def capture(module, args):
        before_head.append(args[0].detach())

    handle = model.head.register_forward_pre_hook(capture)
    try:
        logits = model(prepared)["logits"]
    finally:
        handle.remove()
    if not before_head:
        raise ValueError("The archived model did not call its original prediction head")
    return before_head, logits


@torch.no_grad()
def extract(hydro, gps, view):
    """Capture the tensors that actually feed each archived readout."""
    hydro.eval()
    gps.eval()
    prepared = hydro.prepare(view)
    hidden, hydro_z = capture_head(hydro, prepared)
    del prepared
    if len(hidden) != 1:
        raise ValueError("Unexpected number of HydroTPC head calls")
    prepared = gps.prepare(view)
    pooled, gps_z = capture_head(gps, prepared)
    gps_features = torch.cat(pooled)[prepared["order"]]
    n, h = hidden[0].shape
    if gps_features.shape != (n, 2 * h) or hydro_z.shape != gps_z.shape or hydro_z.shape != (n,):
        raise ValueError("GraphGPS and HydroTPC candidate order or feature shape differs")
    if not all(torch.isfinite(x).all() for x in (hidden[0], gps_features, hydro_z, gps_z)):
        raise ValueError("Nonfinite frozen-model embedding or logit")
    return Features(hidden[0], gps_features, hydro_z, gps_z)
