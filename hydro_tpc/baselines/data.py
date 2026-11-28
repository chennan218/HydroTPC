"""Label-free adapters. Every structural operation stays in one timestamp."""
import hashlib
from collections import OrderedDict
import torch
from torch_geometric.utils import to_undirected

def raw_features(g):
    return torch.cat([(g['values'] * g['observed']).flatten(1),
                      g['observed'].flatten(1), g['context']], 1)

def snapshots(g):
    width = int(g['physical_width']); n = len(g['values'])
    if n % width: raise ValueError('Incomplete timestamp graph')
    edges = g['edges'].detach().cpu(); ids = g['candidates'].detach().cpu()
    if not torch.equal(edges[0] // width, edges[1] // width):
        raise ValueError('Cross-timestamp edge')
    first = ids.masked_fill(ids < 0, n).amin(1); stamps = first // width
    if not ((((ids.clamp_min(0) // width) == stamps[:, None]) | (ids < 0)).all()):
        raise ValueError('Cross-timestamp candidate')
    result = []
    for s in range(n // width):
        ci = torch.where(stamps == s)[0]
        if not len(ci): continue
        take = edges[0] // width == s
        local = to_undirected(edges[:, take] % width, num_nodes=width)
        members = ids[ci].clone(); members[members >= 0] %= width
        digest = hashlib.sha256(local.numpy().tobytes() + members.numpy().tobytes() + str(width).encode()).hexdigest()
        result.append(dict(stamp=s, width=width, indices=ci, edges=local,
                           members=members, key=digest))
    return result

def pool(h, ids):
    valid = ids >= 0
    a = h[ids.clamp_min(0)]
    mean = (a * valid[:, :, None]).sum(1) / valid.sum(1).clamp_min(1)[:, None]
    maximum = a.masked_fill(~valid[:, :, None], -torch.inf).amax(1)
    return torch.cat([mean, maximum], -1)

class GeometryCache:
    """Bound retained static device tensors; eviction never changes a result."""
    def __init__(self,max_bytes=512*1024**2,max_entries=128):
        self.entries=OrderedDict();self.max_bytes=max_bytes;self.max_entries=max_entries
        self.sizes={};self.retained_bytes=0
    def __contains__(self,key):return key in self.entries
    def __len__(self):return len(self.entries)
    @staticmethod
    def size(value):
        if isinstance(value,torch.Tensor):
            if value.layout==torch.sparse_coo:
                return value._nnz()*(value.sparse_dim()*8+value.element_size())
            return value.numel()*value.element_size()
        if isinstance(value,dict):return sum(GeometryCache.size(v) for v in value.values())
        if isinstance(value,(tuple,list)):return sum(GeometryCache.size(v) for v in value)
        return 0
    def __getitem__(self,key):
        value=self.entries[key];self.entries.move_to_end(key);return value
    def __setitem__(self,key,value):
        if key in self:self.retained_bytes-=self.sizes.pop(key)
        self.entries[key]=value;self.entries.move_to_end(key)
        self.sizes[key]=self.size(value);self.retained_bytes+=self.sizes[key]
        while len(self)>1 and (len(self)>self.max_entries or self.retained_bytes>self.max_bytes):
            old,_=self.entries.popitem(last=False);self.retained_bytes-=self.sizes.pop(old)

class SnapshotAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.topology_cache = {};self.device_cache=GeometryCache()

    def device_item(self,item,device):
        key=('basic',item['key'],str(device))
        if key not in self.device_cache:
            self.device_cache[key]={k:item[k].to(device) for k in ('edges','members')}
        return self.device_cache[key]

    def prepare(self, g, structural=None):
        topology = structural.get('topology') if structural else None
        if topology is None: topology = snapshots(g)
        raw=raw_features(g)
        order=structural.get('order') if structural else None
        if order is None:
            order=torch.argsort(torch.cat([i['indices'] for i in topology])).to(raw.device)
        return dict(raw=raw, topology=topology, count=len(g['candidates']),order=order)

    def forward(self, x):
        values = []
        for item in x['topology']:
            w = item['width']; s = item['stamp']; dev = x['raw'].device
            values.append(self.one_snapshot(x['raw'][s*w:(s+1)*w], item))
        return {'logits': torch.cat(values)[x['order']]}
