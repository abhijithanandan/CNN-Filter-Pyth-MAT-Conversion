function assert_close(actual, expected, tol, msg)
  if nargin < 3 || isempty(tol), tol = 1e-4; end
  if nargin < 4, msg = 'values'; end
  d = max(abs(actual(:) - expected(:)));
  if isempty(d), d = 0; end
  if ~(d <= tol)
    error('assert_close: %s differ by %g (tol %g)', msg, d, tol);
  end
  printf('  ok: %s (max abs diff %.3e)\n', msg, d);
end
