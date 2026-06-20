function run_tests()
  here = fileparts(mfilename('fullpath'));
  addpath(fullfile(here, '..'));           % so +pfnet is on the path
  files = dir(fullfile(here, 'test_*.m'));
  nfail = 0;
  for i = 1:numel(files)
    name = files(i).name(1:end-2);
    printf('== %s ==\n', name);
    try
      feval(name);
    catch err
      nfail = nfail + 1;
      printf('  FAIL: %s\n', err.message);
    end
  end
  printf('\n%d/%d test files failed\n', nfail, numel(files));
  if nfail > 0, error('tests failed'); end
end
