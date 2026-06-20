# Hands-on: a pre-defined filter network in MATLAB

This is a small, self-contained tutorial. It shows how a convolutional neural
network can recognise handwritten digits using filters that are **designed by
hand**, not learned by training, and a classifier that is solved in a **single
step** with the pseudo-inverse. It is based on the paper "Convolutional Neural
Networks Do Work with Pre-Defined Filters" (Linse, Barth and Martinetz, 2023).

You only need MATLAB (it also runs in GNU Octave). No toolboxes, no Python, and
no internet: the digit images are already bundled.

## How to run

Open MATLAB, go to this `tutorial/` folder, and type:

```matlab
run_tutorial
```

It prints its progress, shows pictures, and saves them as PNG files in the
`figures/` folder. On a laptop it finishes in a few seconds to half a minute.

## What happens, step by step

The whole idea fits in six steps. Open `run_tutorial.m` and read along: every
step is commented in plain language.

**1. Load the digits.** A small set of handwritten digits (28x28 pixels,
ten classes for the digits 0 to 9).

![example digits](sample_output/example_digits.png)

**2. Build the filters, and look at them.** Instead of learning the convolution
filters, we build them: small oriented edge detectors at eight orientations.
You can see the oriented light/dark patterns. This is the heart of the method.

![predefined filters](sample_output/filters.png)

**3. See what the filters extract.** Run one digit through the filters and look
at the response maps. Each filter lights up where the digit has an edge at that
filter's orientation.

![feature maps](sample_output/feature_maps.png)

**4. Turn every image into features.** For each digit: convolve with every
filter, keep the positive responses (ReLU), shrink each response map by
max-pooling, and stack the numbers into one feature vector.

**5. Solve the classifier in one step.** We do not train. We standardise the
features, write the labels as one-hot columns, and solve one least-squares
system with the pseudo-inverse. That single solve gives the classifier.

**6. Test it.** On the held-out test digits this reaches about **91% accuracy**,
with no training at all. The script also prints a confusion matrix and shows a
few predictions.

![predictions](sample_output/predictions.png)

## The files

- `run_tutorial.m`  the walkthrough you run.
- `make_filters.m`  builds the oriented edge filters.
- `pfn_features.m`  the small network: convolve, ReLU, max-pool, flatten.
- `pinv_classify.m` the closed-form pseudo-inverse classifier.
- `montage_image.m` a helper that tiles many small images into one picture.
- `data/mnist_small.mat` the bundled digits.

## Things to try

- Change the number of orientations in `make_filters(5, 8)` and see how the
  filters and the accuracy change.
- Change the ridge strength `lambda` in the `pinv_classify('fit', ...)` call.
- Change the pooling block size in `pfn_features.m`.

## Going further

The full network from the paper (a deeper residual network, with a learned 1x1
mixing step after the fixed filters) is implemented in the `matlab/+pfnet/`
folder of this repository as an advanced reference. This tutorial keeps a single
fixed-filter layer so the idea stays easy to see.
