"""A shared interface for multivariate time-series anomaly detection."""

from importlib import import_module
from types import MappingProxyType

BASELINES = (
    "ModernTCN",
    "iTransformer",
    "DualTF",
    "AnomalyTransformer",
    "DCdetector",
    "TimesNet",
    "PatchTST",
    "DLinear",
    "NLinear",
    "AutoEncoder",
    "OCSVM",
    "IsolationForest",
    "PCA",
    "HBOS",
    "TFAD",
)
ADDITIONAL = (
    "TranAD",
    "USAD",
    "GDN",
    "MTAD-GAT",
    "OmniAnomaly",
    "DeepSVDD",
    "MSCRED",
    "ECOD",
    "COPOD",
    "DIF",
)
# Preserve the column order of existing score files across changes to the catalog.
METHODS = ("SpectralMixer", *BASELINES, *ADDITIONAL)
GROUPS = MappingProxyType(
    {
        "spectral": ("SpectralMixer", "DualTF", "TFAD"),
        "attention": ("iTransformer", "AnomalyTransformer", "DCdetector", "PatchTST", "TranAD"),
        "temporal": ("ModernTCN", "TimesNet", "DLinear", "NLinear"),
        "graph": ("GDN", "MTAD-GAT"),
        "latent": ("AutoEncoder", "USAD", "OmniAnomaly", "DeepSVDD", "MSCRED"),
        "classical": ("OCSVM", "IsolationForest", "PCA", "HBOS", "ECOD", "COPOD", "DIF"),
    }
)


def resolve(name):
    """Validate against the registry before importing a model."""
    key = name.strip().lower().replace("_", "-")
    for candidate in METHODS:
        if key == candidate.lower():
            return candidate
    raise ValueError(f"Unknown detector {name!r}. Choose one of {', '.join(METHODS)}")


def get_detector(name):
    """Create a fresh detector. Training settings are shared across the neural baselines."""
    slug = resolve(name).lower().replace("-", "_")
    return import_module(f".baselines.{slug}", __name__).Detector()


def detect(train, test, method="SpectralMixer"):
    """Return one anomaly score per row of test. Higher means more anomalous."""
    return get_detector(method).fit(train).score(test)
