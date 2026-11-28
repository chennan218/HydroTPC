import numpy as np
def _domain_weights(logits, uniform_mix, maximum):
    raw = np.exp(logits - logits.max())
    raw /= raw.sum()
    mixed = (1.0 - uniform_mix) * raw + uniform_mix / len(raw)
    # Bounded simplex projection by clipping then redistributing residual mass.
    result = mixed.copy()
    for _ in range(20):
        over = result > maximum
        if not over.any():
            break
        excess = float((result[over] - maximum).sum())
        result[over] = maximum
        free = ~over
        if not free.any():
            break
        room = maximum - result[free]
        result[free] += excess * room / room.sum().clip(min=1e-12)
    result /= result.sum()
    return raw, result

