function [acc, pred] = run_full_pfnet(n_train, n_test)
% RUN_FULL_PFNET  Run the full deep PFNet end to end, with no training.
%   [acc, pred] = RUN_FULL_PFNET(n_train, n_test) runs the complete PFNet
%   feature extractor from matlab/+pfnet/ (the faithful port of the paper's
%   architecture: predefined edge filters, residual double-filter blocks,
%   1x1 channel mixing, pooling) on a subset of the bundled MNIST digits, then
%   classifies the 512-dimensional features with a closed-form pseudo-inverse
%   readout.
%
%   Nothing is trained: the n x n filters are predefined and frozen, the 1x1
%   weights are left at a random initialization, and the classifier is solved in
%   one pseudo-inverse step. This is the fully non-iterative reading of the
%   network. Because the 1x1 projections are random rather than learned, the
%   accuracy is modest; the point is that the whole deep architecture runs and
%   classifies above chance with zero gradient descent.
%
%   The forward pass is loop-based and the network is deep, so this takes a few
%   minutes on the default subset. Pass smaller counts for a quicker run.
%
%   Defaults: 500 training and 250 test digits.
  if nargin < 1, n_train = 500; end
  if nargin < 2, n_test = 250; end

  here = fileparts(mfilename('fullpath'));
  addpath(here);
  d = load(fullfile(here, '..', 'tutorial', 'data', 'mnist_small.mat'));

  cfg = pfnet.default_config();
  cfg.start.stride = 1;            % small-image stem (the digits are 28x28)
  rng(0);                          % reproducible random 1x1 weights
  W = pfnet.random_weights(cfg, 3);

  fprintf('Full PFNet: predefined filters + random 1x1 projections, no training.\n');
  fprintf('Extracting %d train and %d test features (this takes a few minutes)...\n', ...
          n_train, n_test);
  t = tic;
  [Ftr, ytr] = extract(d.Xtrain, d.ytrain, n_train, W, cfg);
  [Fte, yte] = extract(d.Xtest,  d.ytest,  n_test,  W, cfg);
  fprintf('Done in %.0f s.\n', toc(t));

  % standardize features (train statistics), then solve the readout in one step
  mu = mean(Ftr, 1); sd = std(Ftr, 0, 1); sd(sd == 0) = 1;
  Ztr = (Ftr - mu) ./ sd; Zte = (Fte - mu) ./ sd;
  C = 10; Y = zeros(numel(ytr), C);
  for i = 1:numel(ytr), Y(i, ytr(i)) = 1; end
  Wr = pfnet.pinv_readout('fit', Ztr, Y, 1e-1);
  pred = pfnet.pinv_readout('predict', Wr, Zte);
  acc = mean(pred == yte);
  fprintf('\nFull PFNet test accuracy (no training): %.2f%% on %d test digits.\n', ...
          100 * acc, numel(yte));
  fprintf('(Chance is 10%%. For reference, the tutorial single-layer + PINV reaches ~91%%;\n');
  fprintf(' the gap is the cost of leaving the 1x1 projections random instead of learned.)\n');
end


function [F, y] = extract(X, labels, n, W, cfg)
  n = min(n, size(X, 3));
  F = zeros(n, 512);
  y = double(labels(1:n));
  for i = 1:n
    img = double(X(:, :, i)) / 255;
    x = repmat(img, 1, 1, 3);       % the network expects 3 input channels
    F(i, :) = pfnet.pfnet_forward(x, W, cfg).';
  end
end
