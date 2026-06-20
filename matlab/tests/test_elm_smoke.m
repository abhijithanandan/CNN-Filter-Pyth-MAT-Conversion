function test_elm_smoke()
  here = fileparts(mfilename('fullpath'));
  g = load(fullfile(here, '..', '..', 'data', 'golden', 'elm_synth.mat'));
  addpath(fullfile(here, '..', 'elm_noniterative'));
  [acc, pred] = run_elm_pinv(g.X, g.labels, g.W);
  assert_close(numel(pred), numel(g.labels), 0, 'prediction count');
  if ~(acc >= 0 && acc <= 1), error('accuracy out of range: %g', acc); end
  printf('  ELM train accuracy on synthetic batch: %.3f\n', acc);
end
