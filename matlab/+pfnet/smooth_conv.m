function y = smooth_conv(x, k, stride)
  k = double(k);
  stride = double(stride);
  g = pfnet.get_parameterized_filter(k, 'Smooth', 0);
  pad = floor(k / 2);
  [H, W, C] = size(x);
  xp = pfnet.pad_zeros(x, pad);
  Hp = H + 2*pad; Wp = W + 2*pad;
  Hout = floor((Hp - k) / stride) + 1;
  Wout = floor((Wp - k) / stride) + 1;
  y = zeros(Hout, Wout, C);
  gk = rot90(g, 2);
  for c = 1:C
    full = conv2(xp(:, :, c), gk, 'valid');
    y(:, :, c) = full(1:stride:end, 1:stride:end);
  end
end
