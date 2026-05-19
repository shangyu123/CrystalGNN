# Models package
from .cgcnn import CGCNN
from .schnet import SchNet
from .dimenet import DimeNetPlusPlus
from .evidential_cgcnn import EvidentialCGCNN

MODEL_REGISTRY = {
    "cgcnn": CGCNN,
    "schnet": SchNet,
    "dimenet": DimeNetPlusPlus,
    "evidential_cgcnn": EvidentialCGCNN,
}


def get_model(name: str, **kwargs):
    """Instantiate a model by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](**kwargs)
