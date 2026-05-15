from pathlib import Path

import torch

from .ddp import is_main_process


class CheckpointManager:
    """Saves only `best.pt` (by monitored metric) and `last.pt`. Main process only."""

    def __init__(self, out_dir: str | Path, monitor: str = "val_top1", mode: str = "max") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        assert mode in {"max", "min"}
        self.mode = mode
        self.best_value = float("-inf") if mode == "max" else float("inf")
        self.best_epoch = -1

    def _is_better(self, value: float) -> bool:
        if self.mode == "max":
            return value > self.best_value
        return value < self.best_value

    def save(
        self,
        state: dict,
        epoch: int,
        metrics: dict,
    ) -> tuple[Path | None, Path]:
        """Always overwrites last.pt. Updates best.pt if metrics[monitor] improved.

        Returns (best_path_if_updated, last_path).
        """
        if not is_main_process():
            return None, Path()

        last_path = self.out_dir / "last.pt"
        payload = {"state_dict": state, "epoch": epoch, "metrics": metrics}
        torch.save(payload, last_path)

        best_path: Path | None = None
        if self.monitor in metrics:
            v = float(metrics[self.monitor])
            if self._is_better(v):
                self.best_value = v
                self.best_epoch = epoch
                best_path = self.out_dir / "best.pt"
                torch.save(payload, best_path)
        return best_path, last_path
