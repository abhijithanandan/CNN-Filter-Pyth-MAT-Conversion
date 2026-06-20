# CNN Filter Python-to-MATLAB Conversion

Port of the Pre-defined Filter Network (PFNet) from PyTorch to MATLAB, with the
final classification layer replaced by a closed-form pseudo-inverse
(least-squares) readout.

PFNet is a ResNet-style network in which every convolution larger than 1x1 is
fixed to a pre-defined edge or smoothing filter and never trained. Only the 1x1
convolutions, BatchNorm, and the final classifier carry learnable weights. This
project reimplements the network in plain MATLAB code (no toolboxes, so it also
runs under GNU Octave) and solves the last layer in closed form instead of by
gradient descent.

## Two variants

- `matlab/elm_noniterative/`: fully non-iterative. No backpropagation. Fixed
  predefined filters, random 1x1 weights, BatchNorm statistics from one forward
  pass, then a pseudo-inverse readout.
- `matlab/readout_swap/`: the trainable backbone is trained in PyTorch, exported,
  and loaded into the MATLAB port; only the final classifier is replaced by the
  pseudo-inverse readout.

Both share one MATLAB port of the feature extractor in `matlab/+pfnet/`.

## Layout

- `reference/`: original upstream PyTorch code, vendored unmodified, under its
  own license.
- `python/`: training, weight export, and golden-value dump scripts.
- `matlab/`: the shared port, the two variants, and parity tests.
- `docs/specs/`: design document.
- `data/`: datasets, checkpoints, exported weights, golden files (gitignored).

## Design

See `docs/specs/2026-06-20-pfnet-matlab-pinv-design.md`.

## Source

Linse, Barth, Martinetz, "Convolutional Neural Networks Do Work with Pre-Defined
Filters", IJCNN 2023 (arXiv:2411.18388). Reference implementation:
https://github.com/Criscraft/PredefinedFilterNetworks
