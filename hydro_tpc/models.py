from .ablations import DISABLED_COMPONENTS
from .baselines import build_model as baseline
from .structure_model import ScaleViewHydro
NAMES=('hydrotpc','mlp','gcn','gpen','subgnn','graphgps','glass','wlks')
def build(name, p):
    if name == 'hydrotpc' or name in DISABLED_COMPONENTS:
        return ScaleViewHydro(p, disabled=DISABLED_COMPONENTS.get(name))
    if name not in NAMES:
        raise ValueError('Unregistered model: ' + name)
    return baseline(name, p)
