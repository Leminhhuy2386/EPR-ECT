"""Slurm array task k runs several items of hpc/ft_items.json in sequence: items START+k, START+k+N, ...

usage: python scripts/hpc_ft_group.py START STOP N   (array 0..N-1)
"""

from __future__ import annotations

import os
import subprocess
import sys

start, stop, n = (int(v) for v in sys.argv[1:4])
k = int(os.environ["SLURM_ARRAY_TASK_ID"])
here = os.path.dirname(__file__)
rc = 0
for i in range(start + k, stop + 1, n):
    rc |= subprocess.call([sys.executable, "-u", os.path.join(here, "hpc_ft_task.py"), str(i)])
sys.exit(rc)
