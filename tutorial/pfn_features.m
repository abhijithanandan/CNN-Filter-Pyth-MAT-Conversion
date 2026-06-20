function F = pfn_features(X, bank)
% PFN_FEATURES  Turn images into features with the predefined filter network.
%   F = PFN_FEATURES(X, bank) takes images X (H x W x N, values in [0,1]) and a
%   fixed filter bank (k x k x K) and returns a feature matrix F (N x D).
%
%   For each image it runs the small predefined-filter network:
%     1. convolve the image with every fixed filter (one response map each),
%     2. keep the positive responses (ReLU),
%     3. summarise each map by max-pooling over 4x4 blocks (translation
%        tolerance and fewer numbers),
%     4. flatten all the pooled maps into one feature vector.
%   Nothing here is learned: the filters are fixed and there is no training.
  [H, W, N] = size(X);
  K = size(bank, 3);
  p = 4;                                 % pooling block size (28 -> 7)
  Hp = floor(H / p); Wp = floor(W / p);
  F = zeros(N, Hp * Wp * K);

  % Pre-rotate the filters so conv2 computes a correlation (the usual filter
  % sense: the filter is laid on the image without being flipped).
  rk = zeros(size(bank));
  for i = 1:K, rk(:, :, i) = rot90(bank(:, :, i), 2); end

  for n = 1:N
    img = double(X(:, :, n));
    pooled = zeros(Hp, Wp, K);
    for i = 1:K
      resp = conv2(img, rk(:, :, i), 'same');          % oriented edge response
      resp = max(0, resp);                              % ReLU
      blk = reshape(resp, p, Hp, p, Wp);                % group into 4x4 blocks
      pooled(:, :, i) = squeeze(max(max(blk, [], 1), [], 3));   % max per block
    end
    F(n, :) = pooled(:).';
  end
end
