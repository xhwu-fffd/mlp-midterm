import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .ddp import is_main_process


def _git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


class DualLogger:
    """SwanLab + local jsonl dual writer. Only main process writes; other ranks no-op."""

    def __init__(
        self,
        project: str,
        exp_name: str,
        out_dir: str | Path,
        config: dict | None = None,
        use_swanlab: bool = True,
        description: str | None = None,
    ) -> None:
        self.is_main = is_main_process()
        self.out_dir = Path(out_dir)
        self.run = None
        self.jsonl_path: Path | None = None

        if not self.is_main:
            return

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "metrics.jsonl"

        full_cfg = dict(config or {})
        full_cfg["git_commit"] = _git_commit_hash()

        if use_swanlab:
            try:
                import swanlab

                self.run = swanlab.init(
                    project=project,
                    experiment_name=exp_name,
                    description=description or "",
                    config=full_cfg,
                    logdir=str(self.out_dir / "swanlog"),
                )
            except Exception as e:
                print(f"[DualLogger] SwanLab init failed, falling back to jsonl-only: {e}")
                self.run = None

        with open(self.out_dir / "config.json", "w") as f:
            json.dump(full_cfg, f, indent=2, default=str)

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.is_main:
            return
        # Filter NaN/inf to avoid SwanLab choking
        clean = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in metrics.items()}
        if self.run is not None:
            try:
                self.run.log(clean, step=step)
            except Exception as e:
                print(f"[DualLogger] swanlab.log failed: {e}")
        if self.jsonl_path is not None:
            row = {"step": step, **clean}
            with open(self.jsonl_path, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")

    def finish(self) -> None:
        if not self.is_main:
            return
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                pass
