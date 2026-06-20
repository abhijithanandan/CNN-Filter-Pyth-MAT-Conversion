function test_forward()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'forward.mat'));
  cfg = pfnet.default_config();
  feat = pfnet.pfnet_forward(g.x, g.W, cfg);
  assert_close(size(feat,1), size(g.feat,1), 0, 'feature length');
  assert_close(feat, g.feat, 1e-3, 'full forward features');
end
