"""OmegaConf config loader with simple `_base_` inheritance."""
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_cfg(path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    """Load YAML, recursively merge `_base_` parents, then apply CLI overrides."""
    path = Path(path).resolve()
    cfg = _load_with_base(path)
    if overrides:
        cli = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli)
    OmegaConf.resolve(cfg)
    return cfg


def _load_with_base(path: Path) -> DictConfig:
    raw = OmegaConf.load(path)
    base_field = raw.pop("_base_", None) if isinstance(raw, DictConfig) else None
    if base_field is None:
        return raw
    if isinstance(base_field, str):
        bases = [base_field]
    else:
        bases = list(base_field)
    merged = OmegaConf.create({})
    for b in bases:
        b_path = (path.parent / b).resolve()
        merged = OmegaConf.merge(merged, _load_with_base(b_path))
    merged = OmegaConf.merge(merged, raw)
    return merged
