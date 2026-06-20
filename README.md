# Pre-defined filter networks in MATLAB

This repository demonstrates the idea of the paper "Convolutional Neural
Networks Do Work with Pre-Defined Filters" (Linse, Barth and Martinetz, IJCNN
2023): convolution filters that are designed and fixed rather than learned, with
classification solved in closed form by a pseudo-inverse instead of by training.

## Start here: the MATLAB tutorial

The main deliverable is a small, self-contained tutorial in [`tutorial/`](tutorial/).
It is meant for students who know MATLAB but are new to neural networks. It needs
only MATLAB (it also runs in GNU Octave), no toolboxes, no Python, and no
download: the digit images are bundled. Open the `tutorial/` folder and run:

```matlab
run_tutorial
```

You build the oriented edge filters, see what they extract from a handwritten
digit, and classify a small MNIST set with a single pseudo-inverse solve, no
training. It reaches about 91% test accuracy and prints a confusion matrix.

![predefined filters](tutorial/sample_output/filters.png)

See [`tutorial/README.md`](tutorial/README.md) for the step-by-step walkthrough.

## Advanced reference: the full PFNet port

For the curious, the full network from the paper is ported to plain MATLAB/Octave
(no toolboxes) under `matlab/+pfnet/`: a ResNet-style network where every
convolution larger than 1x1 is a fixed pre-defined filter, with the final
classifier replaced by a pseudo-inverse readout. Run it with `run_full_pfnet`
from the `matlab/` folder; see [`matlab/README.md`](matlab/README.md). The port
was built stage by stage and checked numerically against the original PyTorch
implementation; the `python/` scripts and the tests under `matlab/tests/` are
that verification harness (development only, not needed to use the tutorial).

## Layout

- `tutorial/`   the student-facing MATLAB tutorial (start here).
- `matlab/`     the full pre-defined filter network port and its tests.
- `reference/`  the original upstream PyTorch code, vendored unmodified, under its own license.
- `python/`     the verification harness used while building the port (development only).

## Source

Linse, Barth, Martinetz, "Convolutional Neural Networks Do Work with Pre-Defined
Filters", IJCNN 2023 (arXiv:2411.18388). Reference implementation:
https://github.com/Criscraft/PredefinedFilterNetworks
