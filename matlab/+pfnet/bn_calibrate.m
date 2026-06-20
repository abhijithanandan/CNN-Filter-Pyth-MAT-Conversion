function W = bn_calibrate(X, W0, cfg)
  % X: H x W x C x N. Placeholder calibration: returns W0 unchanged.
  % Real BatchNorm calibration over a training set is a Plan 2 item. The
  % synthetic smoke test only needs a numerically stable feature matrix, so
  % the random-init BN stats from the weight dump are sufficient here.
  W = W0;
end
