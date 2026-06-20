function test_pooling()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'pooling.mat'));
  ymp = pfnet.maxpool(g.x, 3, 2, 1);
  assert_close(ymp, g.y_mp, 1e-5, 'max pool');
  ygp = pfnet.global_avg_pool(g.x);
  assert_close(ygp, g.y_gp, 1e-5, 'global avg pool');
end
