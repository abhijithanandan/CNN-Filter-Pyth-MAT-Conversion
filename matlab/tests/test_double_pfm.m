function test_double_pfm()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'double_pfm.mat'));
  cfg1 = struct('k', double(g.k), 'f', double(g.f), 'stride', double(g.stride), ...
                'filter_mode', 'All', 'n_angles', 4);
  cfg2 = cfg1; cfg2.stride = 1;
  blk = struct();
  blk.pfm1 = g.pfm1; blk.cfg1 = cfg1;
  blk.pfm2 = g.pfm2; blk.cfg2 = cfg2;
  blk.down = struct('w1x1', g.down_w1x1, 'norm', g.down_norm, ...
                    'smooth', true, 'stride', double(g.stride));
  y = pfnet.double_pfm(g.x, blk);
  assert_close(y, g.y, 1e-4, 'double PFM block');
end
