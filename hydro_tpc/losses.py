"""Training objectives for HydroTPC."""
from __future__ import annotations
import torch
from torch.nn import functional as F


def _weights(graph, logits):
    w = graph["weights"].to(logits); return w / w.sum().clamp_min(1e-12)


def weighted_bce(logits, graph):
    return (F.binary_cross_entropy_with_logits(logits, graph["labels"].to(logits), reduction="none") * _weights(graph, logits)).sum()


def soft_macro_f1(logits, graph):
    p = logits.sigmoid(); y = graph["labels"].to(logits); w = graph["weights"].to(logits)
    def f1(pos_p, pos_y):
        tp = (w * pos_p * pos_y).sum(); fp = (w * pos_p * (1-pos_y)).sum(); fn = (w * (1-pos_p) * pos_y).sum()
        return (2*tp + 1e-6) / (2*tp + fp + fn + 1e-6)
    return 1.0 - 0.5 * (f1(p, y) + f1(1-p, 1-y))


def pairwise(logits, graph, cap=96):
    y = graph["labels"].to(logits) > .5; pos = torch.where(y)[0]; neg = torch.where(~y)[0]
    if not len(pos) or not len(neg): return logits.sum() * 0
    pos = pos[torch.argsort(logits[pos])[:cap]]; neg = neg[torch.argsort(logits[neg], descending=True)[:cap]]
    return F.softplus(-(logits[pos, None] - logits[neg][None, :])).mean()


def reconstruct(clean, masked, output):
    removed = (clean["observed"] > .5) & ~(masked["observed"] > .5)
    return F.smooth_l1_loss(output["reconstruction"][removed], clean["values"][removed]) if bool(removed.any()) else output["logits"].sum()*0


def contrastive(output, temperature):
    a, c = output["anchor_embedding"], output["context_embedding"]
    if len(a) < 2: return output["logits"].sum()*0
    pos = (a*c).sum(1)/temperature; neg = (a*c.roll(1,0)).sum(1)/temperature
    return .5*(F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos))+F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg)))


def domain_risk(model, clean_input, station_input, indicator_input, graph, p):
    clean, station, indicator = model(clean_input), model(station_input), model(indicator_input)
    outputs = (clean, station, indicator)
    bce = torch.stack([weighted_bce(o["logits"], graph) for o in outputs]).mean()
    macro = torch.stack([soft_macro_f1(o["logits"], graph) for o in outputs]).mean()
    rank = torch.stack([pairwise(o["logits"], graph, int(p["rank_candidates"])) for o in outputs]).mean()
    rec = .5*(reconstruct(clean_input, station_input, station)+reconstruct(clean_input, indicator_input, indicator))
    con = torch.stack([contrastive(o, float(p["contrastive_temperature"])) for o in outputs]).mean()
    consistency = .5*(F.smooth_l1_loss(station["logits"], clean["logits"].detach())+F.smooth_l1_loss(indicator["logits"], clean["logits"].detach()))
    route_balance = torch.stack([(o["attribute_weight"].mean()-.5).square() for o in outputs]).mean()
    trunk = torch.stack([
        weighted_bce(o["anchor_logits"], graph) + soft_macro_f1(o["anchor_logits"], graph)
        for o in outputs
    ]).mean()
    loss = (float(p["classification_weight"])*bce + float(p["macro_f1_weight"])*macro +
            float(p["rank_weight"])*rank + float(p["reconstruction_weight"])*rec +
            float(p["contrastive_weight"])*con + float(p["consistency_weight"])*consistency +
            float(p["route_balance_weight"])*route_balance +
            float(p["hydrosub_auxiliary_weight"])*trunk)
    return loss, {"classification":float(bce.detach()),"soft_macro_f1":float(macro.detach()),
                  "ranking":float(rank.detach()),"reconstruction":float(rec.detach()),
                  "contrastive":float(con.detach()),"consistency":float(consistency.detach()),
                  "route_balance":float(route_balance.detach()),"strong_anchor_auxiliary":float(trunk.detach())}
