from __future__ import annotations

import pytest

from adaptlm.training.distributed import DistributedContext


def test_distributed_init_single_process() -> None:
    ctx = DistributedContext.init(backend="gloo", require_distributed=False)
    assert ctx.rank == 0 and ctx.world_size == 1 and not ctx.initialized
    ctx.barrier()
    ctx.cleanup()


def test_require_dual_gpu_raises() -> None:
    with pytest.raises(RuntimeError, match="Dual-GPU"):
        DistributedContext.init(backend="gloo", require_distributed=True)
