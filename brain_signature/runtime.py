"""Runtime helpers shared by the slurm/ entry points."""

import os


def resolve_n_jobs(n_cores: int = -1) -> int:
    """Worker count: n_cores if positive, else SLURM_CPUS_PER_TASK, else the CPU count."""
    if n_cores > 0:
        return n_cores
    try:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    except (KeyError, ValueError):
        return os.cpu_count() or 1
