function [acc, pred] = run_elm_pinv(X, labels, W)
  here = fileparts(mfilename('fullpath'));
  addpath(fullfile(here, '..'));
  cfg = pfnet.default_config();
  W = pfnet.bn_calibrate(X, W, cfg);
  N = size(X, 4);
  feats = [];
  for n = 1:N
    f = pfnet.pfnet_forward(X(:, :, :, n), W, cfg);
    feats = [feats; f'];         %#ok<AGROW>  N x D
  end
  C = double(max(labels(:)));
  labels = double(labels(:));
  Y = zeros(N, C);
  for n = 1:N, Y(n, labels(n)) = 1; end
  Wr = pfnet.pinv_readout('fit', feats, Y, 1e-3);
  pred = pfnet.pinv_readout('predict', Wr, feats);
  acc = mean(pred == labels);
end
