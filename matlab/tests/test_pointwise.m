function test_pointwise()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'pointwise.mat'));
  yc = pfnet.conv1x1(g.x, g.Wmat);
  assert_close(yc, g.y_conv, 1e-4, '1x1 conv');
  yb = pfnet.batchnorm(g.x, g.bn_mean, g.bn_var, g.bn_gamma, g.bn_beta);
  assert_close(yb, g.y_bn, 1e-4, 'batch norm');
  assert_close(max(0, g.x), g.y_relu, 1e-6, 'relu');
end
