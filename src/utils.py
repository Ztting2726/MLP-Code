import os
import random
import numpy as np


def set_global_seed(seed: int) -> None:
	"""Set seeds for reproducibility."""
	random.seed(seed)
	np.random.seed(seed)
	try:
		import torch  # optional
		torch.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False
	except Exception:
		pass


def ensure_dir(path: str) -> None:
	if path and not os.path.exists(path):
		os.makedirs(path, exist_ok=True)
