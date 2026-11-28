"""Isolate CPU and every CUDA generator touched by torch.manual_seed."""
from contextlib import contextmanager
import random
import numpy as np
import torch

@contextmanager
def isolated_evaluation_rng(seed):
    py_state=random.getstate(); np_state=np.random.get_state()
    devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            yield
    finally:
        random.setstate(py_state); np.random.set_state(np_state)

def selftest():
    import json
    def states():
        return [torch.get_rng_state()]+(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    before=states(); py=random.getstate(); np_before=np.random.get_state(); samples=[]
    for _ in range(2):
        with isolated_evaluation_rng(91701):
            row=[torch.rand(8)]
            for i in range(torch.cuda.device_count()): row.append(torch.rand(8,device=f'cuda:{i}').cpu())
            random.random(); np.random.rand(); samples.append(row)
        assert all(torch.equal(a,b) for a,b in zip(before,states())), 'Torch RNG changed during isolated evaluation'
        assert random.getstate()==py
        actual=np.random.get_state(); assert actual[0]==np_before[0] and np.array_equal(actual[1],np_before[1]) and actual[2:]==np_before[2:]
    assert all(torch.equal(a,b) for a,b in zip(*samples)), 'Evaluation is not repeatable'
    print(json.dumps({'status':'RNG_GUARD_PASS','cuda_devices':torch.cuda.device_count()}))
if __name__=='__main__': selftest()
