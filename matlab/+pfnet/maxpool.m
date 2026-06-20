function y = maxpool(x, k, stride, pad)
  xp = pfnet.pad_neg_inf(x, pad);
  [Hp, Wp, C] = size(xp);
  Hout = floor((Hp - k) / stride) + 1;
  Wout = floor((Wp - k) / stride) + 1;
  y = zeros(Hout, Wout, C);
  for c = 1:C
    for i = 1:Hout
      r = (i - 1) * stride + 1;
      for j = 1:Wout
        col = (j - 1) * stride + 1;
        blk = xp(r:r+k-1, col:col+k-1, c);
        y(i, j, c) = max(blk(:));
      end
    end
  end
end
