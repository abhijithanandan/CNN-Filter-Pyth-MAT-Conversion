function xp = pad_neg_inf(x, p)
  if p == 0, xp = x; return; end
  [H, W, C] = size(x);
  xp = -Inf(H + 2*p, W + 2*p, C);
  xp(p+1:p+H, p+1:p+W, :) = x;
end
