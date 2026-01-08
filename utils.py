import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

LABEL_MAP = {
    "bipolar": 0,
    "depression": 1,
    "schizophrenia": 2,
    "control": 3
}
INV_LABEL_MAP = {v:k for k,v in LABEL_MAP.items()}
