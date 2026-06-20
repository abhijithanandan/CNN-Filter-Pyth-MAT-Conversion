function y = global_avg_pool(x)
  C = size(x, 3);
  y = zeros(C, 1);
  for c = 1:C
    ch = x(:, :, c);
    y(c) = mean(ch(:));
  end
end
