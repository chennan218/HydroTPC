"""Hydrological structural residual for the large-candidate HydroTPC path."""

import torch
from torch import nn

REPRESENTATION_CAP = 0.25
GATE_CEILING = 0.52
CONFIDENCE_FLOOR = 0.15
CONFIDENCE_POWER = 1.35


class DirectionalStructuralResidualInjection(nn.Module):
    """Inject directional hydrological structure into a frozen global representation."""

    def __init__(self, hidden, global_readout):
        super().__init__()
        self.global_readout = global_readout
        for parameter in self.global_readout.parameters():
            parameter.requires_grad_(False)
        self.global_readout.eval()
        self.norm_directional = nn.LayerNorm(hidden, elementwise_affine=False)
        self.norm_global = nn.LayerNorm(2 * hidden, elementwise_affine=False)
        self.residual = nn.Sequential(
            nn.Linear(3 * hidden + 2, hidden), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(hidden, 2 * hidden))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.global_readout.eval()
        return self

    @staticmethod
    def confidence(global_logit, threshold):
        threshold = torch.as_tensor(threshold, dtype=global_logit.dtype,
                                    device=global_logit.device)
        return torch.tanh((global_logit - threshold).abs())

    def forward(self, directional, global_representation, directional_logit,
                global_logit, threshold, enabled=True):
        if not enabled:
            return global_logit
        frozen_logits = torch.stack((directional_logit, global_logit), dim=-1).tanh()
        fused = torch.cat((self.norm_directional(directional),
                           self.norm_global(global_representation), frozen_logits), dim=-1)
        confidence = self.confidence(global_logit, threshold)
        local_gate = GATE_CEILING * (CONFIDENCE_FLOOR +
                     (1.0 - CONFIDENCE_FLOOR) *
                     (1.0 - confidence).pow(CONFIDENCE_POWER))
        correction = local_gate[:, None] * REPRESENTATION_CAP * torch.tanh(self.residual(fused))
        updated = global_representation + correction
        base = self.global_readout(global_representation).squeeze(-1)
        changed = self.global_readout(updated).squeeze(-1)
        return global_logit + (changed - base)
