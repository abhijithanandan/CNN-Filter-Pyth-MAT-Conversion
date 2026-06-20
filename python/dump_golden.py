"""Dump golden values for the Octave parity tests into data/golden/."""
import os
import numpy as np
import torch
import torch.nn as nn
import _ref
from _ref import PredefinedConvnxn, ParameterizedFilterMode
from PFNet import PredefinedFilterModule, DoublePredefinedFilterModule
from pinv_readout import fit as _fit, predict as _predict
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

def dump_predef_conv():
    _ref.set_determinism(0)
    Cin, f, k, K = 3, 16, 3, 16
    conv = PredefinedConvnxn(Cin, Cin*f, stride=2, k=k,
                             filter_mode=ParameterizedFilterMode.All,
                             n_angles=4, requires_grad=False)
    x = torch.randn(1, Cin, 9, 9)
    y = conv(x)                                   # uses internal_weight, groups=Cin
    _ref.savemat(os.path.join(OUT, "predef_conv.mat"), {
        "x": _ref.hwcn(x)[:, :, :, 0],            # H x W x Cin
        "y": _ref.hwcn(y)[:, :, :, 0],            # Hout x Wout x (Cin*f)
        "f": f, "stride": 2, "pad": k // 2})
    print("predef_conv: x", _ref.hwcn(x)[:, :, :, 0].shape, "y", _ref.hwcn(y)[:, :, :, 0].shape)

def dump_pointwise():
    _ref.set_determinism(1)
    Cin, Cout = 4, 6
    x = torch.randn(1, Cin, 5, 5)
    conv = nn.Conv2d(Cin, Cout, 1, bias=False); conv.eval()
    bn = nn.BatchNorm2d(Cin); bn.eval()
    bn.running_mean.data = torch.randn(Cin)
    bn.running_var.data = torch.rand(Cin) + 0.5
    bn.weight.data = torch.randn(Cin); bn.bias.data = torch.randn(Cin)
    y_conv = conv(x)
    y_bn = bn(x)
    y_relu = torch.relu(x)
    _ref.savemat(os.path.join(OUT, "pointwise.mat"), {
        "x": _ref.hwcn(x)[:, :, :, 0],
        "Wmat": conv.weight.data.numpy()[:, :, 0, 0],   # Cout x Cin
        "y_conv": _ref.hwcn(y_conv)[:, :, :, 0],
        "bn_mean": bn.running_mean.numpy(), "bn_var": bn.running_var.numpy(),
        "bn_gamma": bn.weight.data.numpy(), "bn_beta": bn.bias.data.numpy(),
        "y_bn": _ref.hwcn(y_bn)[:, :, :, 0],
        "y_relu": _ref.hwcn(y_relu)[:, :, :, 0]})
    print("pointwise: x (5x5x4), Wmat (6x4), y_conv (5x5x6), y_bn (5x5x4), y_relu (5x5x4)")

def dump_pooling():
    _ref.set_determinism(2)
    x = torch.randn(1, 3, 8, 8)
    mp = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    gp = nn.AdaptiveAvgPool2d((1, 1))
    y_mp = mp(x)
    y_gp = gp(x).reshape(1, -1)                  # 1 x C
    _ref.savemat(os.path.join(OUT, "pooling.mat"), {
        "x": _ref.hwcn(x)[:, :, :, 0],
        "y_mp": _ref.hwcn(y_mp)[:, :, :, 0],
        "y_gp": y_gp.numpy().reshape(-1, 1)})    # C x 1
    print("pooling: x", _ref.hwcn(x)[:, :, :, 0].shape,
          "y_mp", _ref.hwcn(y_mp)[:, :, :, 0].shape,
          "y_gp", y_gp.numpy().reshape(-1, 1).shape)

def _bn_fields(bn):
    return {"mean": bn.running_mean.numpy(), "var": bn.running_var.numpy(),
            "gamma": bn.weight.data.numpy(), "beta": bn.bias.data.numpy()}

def dump_pfm():
    _ref.set_determinism(3)
    m = PredefinedFilterModule(n_channels_in=3, n_channels_out=8,
            filter_mode=ParameterizedFilterMode.All, n_angles=4,
            f=16, k=3, stride=2, activation_layer=nn.ReLU)
    m.eval()
    for bn in (m.norm1, m.norm2):
        bn.running_mean.data = torch.randn(bn.num_features)
        bn.running_var.data = torch.rand(bn.num_features) + 0.5
    x = torch.randn(1, 3, 9, 9)
    y = m(x)
    _ref.savemat(os.path.join(OUT, "pfm.mat"), {
        "x": _ref.hwcn(x)[:, :, :, 0],
        "norm1": _bn_fields(m.norm1),
        "w1x1": m.conv1x1.weight.data.numpy()[:, :, 0, 0],
        "norm2": _bn_fields(m.norm2),
        "y": _ref.hwcn(y)[:, :, :, 0],
        "k": 3, "f": 16, "stride": 2})
    print("pfm: x (9x9x3) -> y", _ref.hwcn(y)[:, :, :, 0].shape)

def dump_double_pfm():
    from PFNet import SmoothConv
    _ref.set_determinism(4)
    blk = DoublePredefinedFilterModule(
        n_channels_in=16, n_channels_out=32, f=1, k=3,
        filter_mode_1=ParameterizedFilterMode.All,
        filter_mode_2=ParameterizedFilterMode.All, n_angles=4, stride=2,
        activation_layer=nn.ReLU)
    down = nn.Sequential(SmoothConv(3),
                         nn.Conv2d(16, 32, 1, stride=2, padding=0, bias=False),
                         nn.BatchNorm2d(32))
    blk.downsample = down
    blk.eval()
    for m in blk.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.data = torch.randn(m.num_features)
            m.running_var.data = torch.rand(m.num_features) + 0.5
    x = torch.randn(1, 16, 10, 10)
    y = blk(x)
    def pfm_p(pfm):
        return {"norm1": _bn_fields(pfm.norm1),
                "w1x1": pfm.conv1x1.weight.data.numpy()[:, :, 0, 0],
                "norm2": _bn_fields(pfm.norm2)}
    _ref.savemat(os.path.join(OUT, "double_pfm.mat"), {
        "x": _ref.hwcn(x)[:, :, :, 0],
        "pfm1": pfm_p(blk.onexonedephtwise1),
        "pfm2": pfm_p(blk.onexonedephtwise2),
        "down_w1x1": down[1].weight.data.numpy()[:, :, 0, 0],
        "down_norm": _bn_fields(down[2]),
        "y": _ref.hwcn(y)[:, :, :, 0],
        "f": 1, "k": 3, "stride": 2})
    print("double_pfm: x (10x10x16) -> y", _ref.hwcn(y)[:, :, :, 0].shape)


def _pfm_p(pfm):
    return {"norm1": _bn_fields(pfm.norm1),
            "w1x1": pfm.conv1x1.weight.data.numpy()[:, :, 0, 0],
            "norm2": _bn_fields(pfm.norm2)}

def forward_to_features(em, x):
    x = em.conv1(x); x = em.relu1(x); x = em.maxpool(x)
    for layer in em.layers:
        x = layer(x)
    x = em.avgpool(x)
    return torch.flatten(x, 1)[0]

def dump_forward():
    net = _ref.make_model(seed=0)
    em = net.embedded_model
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        feat = forward_to_features(em, x)
    W = {"conv1": _pfm_p(em.conv1)}
    layers = []
    for layer in em.layers:                      # nn.Sequential of blocks
        blocks = []
        for blk in layer:
            entry = {"pfm1": _pfm_p(blk.onexonedephtwise1),
                     "pfm2": _pfm_p(blk.onexonedephtwise2)}
            ds = blk.downsample
            if isinstance(ds, nn.Sequential):
                entry["down_w1x1"] = ds[1].weight.data.numpy()[:, :, 0, 0]
                entry["down_norm"] = _bn_fields(ds[2])
                entry["down_stride"] = ds[1].stride[0]
            blocks.append(entry)
        # Force a cell array (object array) on the MATLAB side so the block
        # dicts can be indexed with {i} regardless of differing keys.
        cells = np.empty(len(blocks), dtype=object)
        for i, b in enumerate(blocks):
            cells[i] = b
        layers.append({"blocks": cells})
    # Force the layer list to a cell array as well for consistent {i} indexing.
    layer_cells = np.empty(len(layers), dtype=object)
    for i, l in enumerate(layers):
        layer_cells[i] = l
    W["layers"] = layer_cells
    _ref.savemat(os.path.join(OUT, "forward.mat"),
                 {"x": _ref.hwcn(x)[:, :, :, 0], "W": W,
                  "feat": feat.numpy().reshape(-1, 1)})
    print("forward: x (32x32x3) -> feat", feat.numpy().reshape(-1, 1).shape)


def dump_pinv():
    rng = np.random.RandomState(7)
    N, D, C = 40, 12, 5
    F = rng.randn(N, D)
    y = rng.randint(0, C, size=N)
    Y = np.eye(C)[y]
    W = _fit(F, Y, lam=0.0)
    pred = _predict(W, F)
    _ref.savemat(os.path.join(OUT, "pinv.mat"),
                 {"F": F, "Y": Y, "W": W, "pred": pred.reshape(-1, 1) + 1})
    print("pinv: F", F.shape, "Y", Y.shape, "W", W.shape, "pred", pred.reshape(-1, 1).shape)


def dump_elm_synth():
    net = _ref.make_model(seed=0, n_classes=3)
    em = net.embedded_model
    _ref.set_determinism(0)
    Xb = torch.randn(6, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    W = {"conv1": _pfm_p(em.conv1)}
    layers = []
    for layer in em.layers:
        blocks = []
        for blk in layer:
            entry = {"pfm1": _pfm_p(blk.onexonedephtwise1),
                     "pfm2": _pfm_p(blk.onexonedephtwise2)}
            ds = blk.downsample
            if isinstance(ds, nn.Sequential):
                entry["down_w1x1"] = ds[1].weight.data.numpy()[:, :, 0, 0]
                entry["down_norm"] = _bn_fields(ds[2])
                entry["down_stride"] = ds[1].stride[0]
            blocks.append(entry)
        cells = np.empty(len(blocks), dtype=object)
        for i, b in enumerate(blocks):
            cells[i] = b
        layers.append({"blocks": cells})
    layer_cells = np.empty(len(layers), dtype=object)
    for i, lyr in enumerate(layers):
        layer_cells[i] = lyr
    W["layers"] = layer_cells
    X = _ref.hwcn(Xb)
    _ref.savemat(os.path.join(OUT, "elm_synth.mat"),
                 {"X": X, "labels": labels.numpy().reshape(-1, 1) + 1, "W": W})
    print("elm_synth: X", X.shape, "labels", labels.numpy().reshape(-1, 1).shape)


def main():
    os.makedirs(OUT, exist_ok=True)
    print("golden dir:", os.path.abspath(OUT))
    dump_filters()
    dump_predef_conv()
    dump_pointwise()
    dump_pooling()
    dump_pfm()
    dump_double_pfm()
    dump_forward()
    dump_pinv()
    dump_elm_synth()

if __name__ == "__main__":
    main()
