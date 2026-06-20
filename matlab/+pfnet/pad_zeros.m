function xp = pad_zeros(x, p)
  if p == 0, xp = x; return; end
  [H, W, C] = size(x);
  xp = zeros(H + 2*p, W + 2*p, C);
  xp(p+1:p+H, p+1:p+W, :) = x;
end
