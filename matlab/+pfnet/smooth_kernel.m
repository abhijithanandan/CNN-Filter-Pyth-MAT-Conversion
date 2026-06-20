function out = smooth_kernel(x, y, sigma)
  r = sqrt(x.^2 + y.^2);
  out = exp(-0.5 * (r ./ sigma).^2);
end
