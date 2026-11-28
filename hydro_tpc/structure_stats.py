"""Label-free, equal-source-basin normalization of five existing context columns."""
import numpy as np

FEATURES = ('stream_order_div10', 'log1p_discharge_div10',
            'log1p_upland_area_div15', 'in_degree_div4', 'out_degree_div4')
CONTEXT_COLUMNS = (2, 3, 4, 5, 6)
SCALE_FLOOR = 0.05
CLIP = 4.0


def fit_equal_basin(arrays):
    """Each item contains only one source basin's training-node context[:,2:7]."""
    xs = [np.asarray(x, dtype=np.float64) for x in arrays]
    if not xs or any(x.ndim != 2 or x.shape[1] != 5 or len(x) == 0
                     or not np.isfinite(x).all() for x in xs):
        raise ValueError('Expected nonempty finite (training_nodes,5) per source')
    center = np.mean([x.mean(0) for x in xs], axis=0)
    variance = np.mean([np.square(x - center).mean(0) for x in xs], axis=0)
    scale = np.maximum(np.sqrt(variance), SCALE_FLOOR)
    return center.astype(np.float32), scale.astype(np.float32)


def describe(array, center, scale):
    array = np.asarray(array, dtype=np.float64)
    z = (array - center) / scale
    return dict(rows=len(array), mean=array.mean(0).tolist(),
                std=array.std(0).tolist(), normalized_mean=z.mean(0).tolist(),
                clipped_fraction=(np.abs(z) > CLIP).mean(0).tolist())
