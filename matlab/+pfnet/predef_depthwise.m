function y = predef_depthwise(x, bank, f, stride, pad)
  f = double(f); stride = double(stride); pad = double(pad);
  [H, W, Cin] = size(x);
  k = size(bank, 1);
  K = size(bank, 3);
  Cout = Cin * f;
  xp = pfnet.pad_zeros(x, pad);
  Hp = H + 2*pad; Wp = W + 2*pad;
  Hout = floor((Hp - k) / stride) + 1;
  Wout = floor((Wp - k) / stride) + 1;
  y = zeros(Hout, Wout, Cout);
  for c = 1:Cout
    in_ch = floor((c - 1) / f) + 1;
    bidx  = mod(c - 1, K) + 1;
    full  = conv2(xp(:, :, in_ch), rot90(bank(:, :, bidx), 2), 'valid');
    y(:, :, c) = full(1:stride:end, 1:stride:end);
  end
end
