function test_pfm()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'pfm.mat'));
  cfg = struct('k', double(g.k), 'f', double(g.f), 'stride', double(g.stride), ...
               'filter_mode', 'All', 'n_angles', 4);
  p = struct('norm1', g.norm1, 'w1x1', g.w1x1, 'norm2', g.norm2);
  y = pfnet.predefined_filter_module(g.x, p, cfg);
  assert_close(y, g.y, 1e-4, 'PFM forward');
end
