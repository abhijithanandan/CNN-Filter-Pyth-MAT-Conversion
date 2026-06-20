function cfg = default_config()
  cfg.start = struct('k', 3, 'filter_mode', 'All', 'n_angles', 4, ...
                     'f', 16, 'stride', 2);
  cfg.blocks = {};
  for i = 0:3
    c = struct('k', 3, 'filter_mode_1', 'All', 'filter_mode_2', 'All', ...
               'n_angles', 4, 'n_blocks', 2, 'f', 1);
    if i > 0, c.stride = 2; else, c.stride = 1; end
    cfg.blocks{end+1} = c;
  end
end
