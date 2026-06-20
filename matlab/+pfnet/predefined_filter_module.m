function y = predefined_filter_module(x, p, cfg)
  k      = double(cfg.k);
  f      = double(cfg.f);
  stride = double(cfg.stride);
  pad    = floor(k / 2);
  bank = pfnet.filter_bank(k, cfg.filter_mode, cfg.n_angles);
  y = pfnet.predef_depthwise(x, bank, f, stride, pad);
  y = pfnet.batchnorm(y, p.norm1.mean, p.norm1.var, p.norm1.gamma, p.norm1.beta);
  y = max(0, y);
  y = pfnet.conv1x1(y, p.w1x1);
  y = pfnet.batchnorm(y, p.norm2.mean, p.norm2.var, p.norm2.gamma, p.norm2.beta);
end
