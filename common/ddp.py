import os

import torch
import torch.distributed as dist


def init_ddp() -> tuple[int, int, int]:
    """Initialize torch.distributed under torchrun. Returns (rank, world_size, local_rank).

    Falls back to single-process mode (rank=0, world=1) if env vars are absent.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        return rank, world_size, local_rank

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 1, 0


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process() -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    rt = tensor.detach().clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt


def all_gather_concat(tensor: torch.Tensor) -> torch.Tensor:
    """All-gather then concat along dim 0. Tensor must be same shape across ranks (except dim 0)."""
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    world = dist.get_world_size()
    sizes = [torch.zeros(1, dtype=torch.long, device=tensor.device) for _ in range(world)]
    dist.all_gather(sizes, torch.tensor([tensor.size(0)], device=tensor.device))
    max_n = int(max(s.item() for s in sizes))
    pad_shape = list(tensor.shape)
    pad_shape[0] = max_n
    padded = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    padded[: tensor.size(0)] = tensor
    gathered = [torch.zeros_like(padded) for _ in range(world)]
    dist.all_gather(gathered, padded)
    out = []
    for g, s in zip(gathered, sizes):
        out.append(g[: int(s.item())])
    return torch.cat(out, dim=0)
