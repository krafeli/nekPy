
import numpy as np
from pathlib import Path
from tqdm import tqdm

from nekPy.utils.io import read_probes

root = Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/pert")
dirs = [p for p in root.rglob("Rek*/out") if p.is_dir()]
for p in tqdm(dirs):
    print(p)
    read_probes(p)
