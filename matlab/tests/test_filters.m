function test_filters()
  g = load(fullfile(fileparts(mfilename('fullpath')), '..', '..', ...
                    'data', 'golden', 'filters.mat'));
  bank = pfnet.filter_bank(3, 'All', 4);
  assert_close(size(bank,3), 16, 1, 'bank count');
  assert_close(bank, g.bank_all_k3_a4, 1e-6, 'predefined bank');
end
