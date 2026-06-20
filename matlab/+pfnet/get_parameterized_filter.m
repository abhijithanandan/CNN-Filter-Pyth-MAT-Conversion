function data = get_parameterized_filter(k, mode, phi)
  border = 0.5 * (k - 1);
  v = linspace(-border, border, k);
  [xx, yy] = meshgrid(v, v);
  switch mode
    case 'Even'
      data = pfnet.saddle(xx, yy, phi, 0.15*k, false);
      data = data - mean(data(:));
    case 'Uneven'
      data = pfnet.saddle(xx, yy, phi, 0.3*k, true);
      data = data - mean(data(:));
    case 'Smooth'
      data = pfnet.smooth_kernel(xx, yy, 0.25*k);
  end
  data = data ./ sum(abs(data(:)));
end
