function bank = make_filters(k, n_angles)
% MAKE_FILTERS  Build a bank of predefined oriented edge filters.
%   bank = MAKE_FILTERS(k, n_angles) returns a k-by-k-by-K stack of fixed
%   edge-detecting filters at n_angles orientations.
%
%   The key idea of a "pre-defined filter" network is that these filters are
%   DESIGNED, not learned by training. We build them from a Gaussian edge
%   profile (Linse, Barth and Martinetz, IJCNN 2023). For each orientation we
%   make an "even" edge (symmetric, like a bar) and an "uneven" edge
%   (antisymmetric, like a step), and we keep both polarities (the filter and
%   its negative). Each filter is normalised so its absolute values sum to 1.
  if nargin < 1, k = 5; end
  if nargin < 2, n_angles = 8; end

  angles = (0:n_angles-1) * (180 / n_angles);   % orientations, in degrees
  base = {};
  for a = angles
    base{end+1} = oriented_edge(k, a, 'uneven');   %#ok<AGROW>
    base{end+1} = oriented_edge(k, a, 'even');     %#ok<AGROW>
  end

  % Keep both polarities so a strong response can come from either side.
  bank = zeros(k, k, 2 * numel(base));
  j = 1;
  for i = 1:numel(base)
    bank(:, :, j) = -base{i}; j = j + 1;
    bank(:, :, j) =  base{i}; j = j + 1;
  end
end


function f = oriented_edge(k, phi_deg, kind)
% Build one oriented edge filter of size k at orientation phi (degrees).
  b = 0.5 * (k - 1);
  v = linspace(-b, b, k);
  [xx, yy] = meshgrid(v, v);

  phi = phi_deg * pi / 180;
  ang = abs(phi - atan2(yy, xx));       % angular distance to the orientation
  r   = sqrt(xx.^2 + yy.^2);
  proj = cos(ang) .* r;                 % signed distance along the edge normal

  if strcmp(kind, 'uneven')
    sigma = 0.3 * k;
    f = 1 - exp(-0.5 * (proj / sigma).^2);
    f(ang > 0.5 * pi) = -f(ang > 0.5 * pi);    % flip sign across the edge
  else  % 'even'
    sigma = 0.15 * k;
    f = 2 * exp(-0.5 * (proj / sigma).^2);
  end

  f = f - mean(f(:));                   % zero mean, so flat regions give 0
  f = f / sum(abs(f(:)));               % L1 normalise
end
