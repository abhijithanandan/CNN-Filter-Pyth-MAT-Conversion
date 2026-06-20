function y = conv1x1(x, Wmat, b)
  [H, W, Cin] = size(x);
  Cout = size(Wmat, 1);
  Xc = reshape(x, H*W, Cin);
  Yc = Xc * Wmat.';
  if nargin > 2 && ~isempty(b), Yc = Yc + b(:).'; end
  y = reshape(Yc, H, W, Cout);
end
