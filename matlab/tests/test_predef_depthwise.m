function test_predef_depthwise()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'predef_conv.mat'));
  bank = pfnet.filter_bank(3, 'All', 4);
  y = pfnet.predef_depthwise(g.x, bank, g.f, g.stride, g.pad);
  assert_close(size(y,3), size(g.y,3), 0, 'channel count');
  assert_close(y, g.y, 1e-4, 'predefined depthwise conv');
end
