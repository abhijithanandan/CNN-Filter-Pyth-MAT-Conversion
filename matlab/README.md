# Full PFNet port (advanced reference)

This folder is the complete MATLAB/Octave port of the network from the paper
"Convolutional Neural Networks Do Work with Pre-Defined Filters" (Linse, Barth
and Martinetz, 2023): a ResNet-18-style network (PFNet18) where every
convolution larger than 1x1 is a fixed, predefined edge filter, with residual
double-filter blocks, 1x1 channel mixing, BatchNorm, and global average pooling.

It is the deeper counterpart to the student tutorial in `../tutorial/`, which
keeps a single fixed-filter layer so the idea stays easy to see. Everything here
is plain MATLAB with no toolboxes, so it also runs in GNU Octave.

## Correctness

The port was built one layer at a time and checked numerically against the
original PyTorch implementation using fixed weights and inputs. Every layer
matches to better than 1e-6, and the full forward pass matches end to end to
about 6.5e-9 (floating-point rounding level). The scripts in `../python/` and the
tests in `tests/` are that verification harness; they are development tooling and
are not needed to use the port.

## Run the full network

From this folder, in MATLAB or Octave:

```matlab
run_full_pfnet          % defaults: 500 train, 250 test digits
```

This runs the complete deep network on the bundled MNIST digits with **no
training**: the predefined filters are fixed, the 1x1 projection weights are left
at a random initialization, and the classifier is solved in one pseudo-inverse
step. The forward pass is loop-based and the network is deep, so it takes a few
minutes. Pass smaller counts for a quicker run, for example `run_full_pfnet(150, 100)`.

Because the 1x1 projections are random rather than learned, the accuracy is
modest: about 80 percent on the default subset (measured 79.6 percent on 500
train and 250 test digits). That is well above the 10 percent chance level and
shows the whole deep architecture runs and classifies with zero gradient descent,
but it is below the simpler tutorial (~91 percent), which is the cost of leaving
the 1x1 projections random instead of learned. In the paper these 1x1 weights are
trained by gradient descent.

## Layout

```
+pfnet/
  saddle.m, smooth_kernel.m, get_parameterized_filter.m, filter_bank.m
                              # the predefined edge / smoothing filters
  predef_depthwise.m          # fixed predefined depthwise convolution
  conv1x1.m, batchnorm.m      # pointwise convolution and eval-mode batch norm
  maxpool.m, global_avg_pool.m, pad_zeros.m, pad_neg_inf.m
  predefined_filter_module.m  # one PFM: predefined conv -> BN -> relu -> 1x1 -> BN
  smooth_conv.m, double_pfm.m # the residual double-filter block
  pfnet_forward.m             # the full feature extractor
  default_config.m            # the architecture config (matches example.py)
  random_weights.m            # build untrained random weights for the forward
  pinv_readout.m              # closed-form least-squares readout
  bn_calibrate.m              # BatchNorm calibration hook
run_full_pfnet.m              # the runnable demo described above
elm_noniterative/, readout_swap/   # variant entry points
tests/                        # numerical parity tests against PyTorch (dev only)
```
