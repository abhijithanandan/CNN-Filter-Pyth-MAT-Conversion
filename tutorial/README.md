# Hands-on: a pre-defined filter network in MATLAB

This is a small, self-contained tutorial. It shows how a convolutional neural
network can recognise handwritten digits using filters that are **designed by
hand**, not learned by training, and a classifier that is solved in a **single
step** with the pseudo-inverse. It is based on the paper "Convolutional Neural
Networks Do Work with Pre-Defined Filters" (Linse, Barth and Martinetz, 2023).

You need MATLAB; the code uses no toolboxes, so it also runs in GNU Octave
(which is how this version was checked). No Python and no internet: the digit
images are already bundled.

## How to run

Open MATLAB, go to this `tutorial/` folder, and type:

```matlab
run_tutorial
```

It prints its progress, shows pictures, and saves them as PNG files in the
`figures/` folder. On a laptop it finishes in a few seconds to half a minute.

## What happens, step by step

The whole idea fits in eight steps. Open `run_tutorial.m` and read along: every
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
with no training at all, and prints a confusion matrix.

**7. How much do the predefined filters help?** This is the paper's main point.
Run the same pseudo-inverse classifier on the raw pixels (no filters) and on the
predefined-filter features:

- raw pixels: about **75%**
- predefined-filter features: about **91%**

So the designed filters add roughly **16 points**. The fixed, hand-built filters
are doing real work.

**8. Do we even need training?** This is a separate question (not from the paper)
about whether the closed-form pseudo-inverse can stand in for a trained
classifier. Train a linear classifier by gradient descent on the same features
and compare:

- pseudo-inverse, no training: about **91%**
- trained by gradient descent: about **96%**

Training wins by about **5 points** here, but the no-training solve gets most of
the way with a single line of linear algebra. That trade-off (a bit of accuracy
for no training at all) is the interesting part.

![predictions](sample_output/predictions.png)

The script ends by showing a few test digits with their predicted labels.

## The files

- `run_tutorial.m`  the walkthrough you run.
- `make_filters.m`  builds the oriented edge filters.
- `pfn_features.m`  the small network: convolve, ReLU, max-pool, flatten.
- `pinv_classify.m` the closed-form pseudo-inverse classifier (no training).
- `softmax_classify.m` a linear classifier trained by gradient descent, for the comparison.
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
