"""Dump golden values for the Octave parity tests into data/golden/."""
import os
import _ref
from _ref import PredefinedConvnxn, ParameterizedFilterMode
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "golden")

def dump_filters():
    # The exact bank PyTorch builds for the start config: k=3, All, n_angles=4.
    conv = PredefinedConvnxn(n_channels_in=1, n_channels_out=16, stride=1,
                             k=3, filter_mode=ParameterizedFilterMode.All,
                             n_angles=4, requires_grad=False)
    bank = conv.weight.data.numpy()[:, 0, :, :]      # K x k x k
    bank = bank.transpose(1, 2, 0)                    # k x k x K
    _ref.savemat(os.path.join(OUT, "filters.mat"), {"bank_all_k3_a4": bank})
    print("filters: bank", bank.shape)

def main():
    os.makedirs(OUT, exist_ok=True)
    print("golden dir:", os.path.abspath(OUT))
    dump_filters()

if __name__ == "__main__":
    main()
