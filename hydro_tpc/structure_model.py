"""Original Hydro with source-training-only normalization; no new parameters."""
import numpy as np
import torch
from .model import HydroRebuild
from .structure_stats import FEATURES, CONTEXT_COLUMNS, CLIP, fit_equal_basin, describe

MODEL = 'hydro_hard_station_groupweight'
NORMALIZED_TASK_SHARE = 0.25
SCALE_CONSISTENCY_WEIGHT = 0.05
SCALE_WARMUP = 20


class ScaleViewHydro(HydroRebuild):
    def __init__(self, p, disabled=None):
        super().__init__('hydro_rebuild_full', p, disabled=disabled)
        self.register_buffer('source_structure_center', torch.zeros(5))
        self.register_buffer('source_structure_scale', torch.ones(5))
        self.register_buffer('source_structure_fitted', torch.tensor(False))

    @torch.no_grad()
    def fit_source_structure(self, graphs):
        # No labels, group IDs, validation contexts, or heldout file are consulted.
        if bool(self.source_structure_fitted):
            raise RuntimeError('Normalization may be fitted only once')
        arrays = []
        for g in graphs:
            assert bool(g['train'].all()) and not bool(g['val'].any())
            keep = g['training_nodes']
            assert bool((g['node_year'][keep] >= 2012).all())
            assert bool((g['node_year'][keep] <= 2014).all())
            assert not bool(g['context'][~keep].any()), '2015 context not erased'
            arrays.append(g['context'][keep, 2:7].detach().cpu().numpy())
        center, scale = fit_equal_basin(arrays)
        self.source_structure_center.copy_(torch.as_tensor(center, device=self.source_structure_center.device))
        self.source_structure_scale.copy_(torch.as_tensor(scale, device=self.source_structure_scale.device))
        self.source_structure_fitted.fill_(True)
        return dict(features=list(FEATURES), context_columns=list(CONTEXT_COLUMNS),
                    center=center.tolist(), scale=scale.tolist(), clip=CLIP,
                    fitting='equal-basin first/second moments of source 2012-2014 training nodes',
                    fitted_with_labels=False, fitted_with_validation=False,
                    target_used=False, added_trainable_parameters=0,
                    per_source={g['basin']: describe(x, center, scale)
                                for g, x in zip(graphs, arrays)})

    def prepare(self, g, structural=None):
        if self.disabled == 'structure_normalization':
            return super().prepare(g, structural)
        if not bool(self.source_structure_fitted):
            raise RuntimeError('Fit source-training statistics before prepare')
        x = super().prepare(g, structural)
        raw = x['raw'].clone()
        # Raw: 8 values + 8 observation flags + 11 context columns.
        # Preserve calendar context 0:2, node-type flags 7:11, and erased snapshots.
        active = g['context'].abs().sum(-1, keepdim=True) > 0
        raw[:, 18:23] = ((raw[:, 18:23] - self.source_structure_center)
                        / self.source_structure_scale).clamp(-CLIP, CLIP) * active
        x['normalized_raw'] = raw
        return x

    @staticmethod
    def normalized_view(x):
        return dict(x, raw=x['normalized_raw'])

    def training_views(self, inputs, alternate):
        """Match dropout masks for raw/normalized views at identical missingness."""
        outputs=[];cpu_state=None;cuda_state=None
        dev=inputs[alternate]['raw'].device
        for index,x in enumerate(inputs):
            if index==alternate:
                cpu_state=torch.get_rng_state()
                if dev.type=='cuda':cuda_state=torch.cuda.get_rng_state(dev)
            outputs.append(self(x))
        with torch.random.fork_rng(devices=[dev.index] if dev.type=='cuda' else []):
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:torch.cuda.set_rng_state(cuda_state,dev)
            normalized=self(self.normalized_view(inputs[alternate]))
        return outputs,normalized







