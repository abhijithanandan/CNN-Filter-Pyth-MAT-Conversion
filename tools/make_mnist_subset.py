"""Build the small bundled MNIST subset used by the MATLAB tutorial.

Dev-only helper. Downloads the public MNIST IDX files, takes a balanced subset,
and writes tutorial/data/mnist_small.mat with:
  Xtrain  uint8  28 x 28 x Ntrain
  ytrain  double Ntrain x 1   (class k = digit k-1, so 1..10)
  Xtest, ytest  likewise

Students never run this; they just load the committed .mat.
"""
import gzip
import os
import urllib.request
import numpy as np
from scipy.io import savemat

BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
PER_CLASS_TRAIN = 300
PER_CLASS_TEST = 100
OUT = os.path.join(os.path.dirname(__file__), "..", "tutorial", "data", "mnist_small.mat")


def _fetch(name):
    raw = urllib.request.urlopen(BASE + name, timeout=60).read()
    return gzip.decompress(raw)


def _images(buf):
    magic, n, rows, cols = np.frombuffer(buf[:16], dtype=">i4")
    assert magic == 2051, magic
    data = np.frombuffer(buf[16:], dtype=np.uint8).reshape(n, rows, cols)
    return data


def _labels(buf):
    magic, _n = np.frombuffer(buf[:8], dtype=">i4")
    assert magic == 2049, magic
    return np.frombuffer(buf[8:], dtype=np.uint8)


def _subset(images, labels, per_class):
    keep = []
    for d in range(10):
        idx = np.where(labels == d)[0][:per_class]
        keep.append(idx)
    keep = np.concatenate(keep)
    rng = np.random.RandomState(0)
    rng.shuffle(keep)
    X = images[keep].transpose(1, 2, 0)          # 28 x 28 x N
    y = (labels[keep].astype(np.float64) + 1.0).reshape(-1, 1)   # class = digit + 1
    return np.ascontiguousarray(X), y


def main():
    tr_img = _images(_fetch(FILES["train_images"]))
    tr_lab = _labels(_fetch(FILES["train_labels"]))
    te_img = _images(_fetch(FILES["test_images"]))
    te_lab = _labels(_fetch(FILES["test_labels"]))
    Xtr, ytr = _subset(tr_img, tr_lab, PER_CLASS_TRAIN)
    Xte, yte = _subset(te_img, te_lab, PER_CLASS_TEST)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    savemat(OUT, {"Xtrain": Xtr.astype(np.uint8), "ytrain": ytr,
                  "Xtest": Xte.astype(np.uint8), "ytest": yte},
            do_compression=True)
    print("wrote", os.path.abspath(OUT),
          "train", Xtr.shape, "test", Xte.shape)


if __name__ == "__main__":
    main()
