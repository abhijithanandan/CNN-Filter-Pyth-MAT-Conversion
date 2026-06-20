function test_pinv_readout()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'pinv.mat'));
  Wr = pfnet.pinv_readout('fit', g.F, g.Y, 0);
  assert_close(Wr, g.W, 1e-6, 'readout weights');
  pred = pfnet.pinv_readout('predict', Wr, g.F);
  assert_close(pred, g.pred, 0, 'readout predictions');
end
