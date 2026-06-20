function bank = filter_bank(k, mode, n_angles)
  phis = (0:n_angles-1) * (180 / n_angles);   % linspace(0,180,n_angles,endpoint=False)
  base = {};
  if any(strcmp(mode, {'Uneven', 'All'}))
    for p = phis, base{end+1} = pfnet.get_parameterized_filter(k, 'Uneven', p); end
  end
  if any(strcmp(mode, {'Even', 'All'}))
    for p = phis, base{end+1} = pfnet.get_parameterized_filter(k, 'Even', p); end
  end
  % each base filter followed by [-f, +f]
  kernels = {};
  for i = 1:numel(base)
    kernels{end+1} = -base{i};
    kernels{end+1} =  base{i};
  end
  K = numel(kernels);
  bank = zeros(k, k, K);
  for i = 1:K, bank(:, :, i) = kernels{i}; end
end
