"""Load selected, unmodified definitions from pinned author source files.

This avoids importing old experiment runners and their global configuration.
The full author files and their licences are shipped in upstream/.
"""
import ast
import functools
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def definitions(relative, names, namespace, module_name=None):
    path = ROOT / 'upstream' / relative
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError('Missing upstream definition: ' + str(path))
    module_name = module_name or '_hydro_official_' + relative.replace('/', '_').replace('.', '_')
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.__dict__.update(namespace)
    sys.modules[module_name] = module
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module

def function_namespace():
    import inspect, math, typing
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    result = dict(vars(typing))
    import torch_geometric.typing as pyg_types
    result.update({k:getattr(pyg_types,k) for k in ('Adj','OptTensor','OptPairTensor','Size')})
    result.update(torch=torch, nn=nn, F=F, Tensor=torch.Tensor, Path=Path,
                  inspect=inspect, math=math)
    return result
