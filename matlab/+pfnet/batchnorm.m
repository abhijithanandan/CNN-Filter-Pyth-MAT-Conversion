function y = batchnorm(x, mean_, var_, gamma, beta, eps)
  if nargin < 6 || isempty(eps), eps = 1e-5; end
  C = size(x, 3);
  y = zeros(size(x));
  for c = 1:C
    y(:, :, c) = (x(:, :, c) - mean_(c)) ./ sqrt(var_(c) + eps) ...
                 .* gamma(c) + beta(c);
  end
end
