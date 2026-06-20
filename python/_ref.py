import os, sys, numpy as np, torch
from scipy.io import savemat as _savemat

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from PFNet import (PFNet, get_parameterized_filter, ParameterizedFilterMode,
                   PredefinedConvnxn)  # noqa: E402

def set_determinism(seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

def hwcn(t):
    # torch NCHW -> numpy H x W x C x N
    return t.detach().numpy().transpose(2, 3, 1, 0)

def make_model(seed=0, n_classes=102):
    set_determinism(seed)
    net = PFNet(n_classes=n_classes)
    net.eval()
    return net

def savemat(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _savemat(path, d, do_compression=True)
