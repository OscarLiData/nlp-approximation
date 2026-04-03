import numpy as np
import torch

def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
