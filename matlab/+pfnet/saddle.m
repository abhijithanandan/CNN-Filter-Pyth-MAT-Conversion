function out = saddle(x, y, phi, sigma, uneven)
  a = atan2(y, x);
  phi = phi * pi / 180;
  a = abs(phi - a);
  r = sqrt(x.^2 + y.^2);
  c = cos(a) .* r;
  if uneven
    out = 1 - exp(-0.5 * (c ./ sigma).^2);
    out(a > 0.5*pi) = -out(a > 0.5*pi);
  else
    out = 2 .* exp(-0.5 * (c ./ sigma).^2);
  end
end
