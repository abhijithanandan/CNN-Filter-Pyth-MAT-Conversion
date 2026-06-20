function y = double_pfm(x, blk)
  out = pfnet.predefined_filter_module(x, blk.pfm1, blk.cfg1);
  out = max(0, out);
  out = pfnet.predefined_filter_module(out, blk.pfm2, blk.cfg2);
  if isfield(blk, 'down') && ~isempty(blk.down)
    d = x;
    if blk.down.smooth
      d = pfnet.smooth_conv(d, 3, blk.down.stride);
      d = pfnet.conv1x1(d, blk.down.w1x1);
    else
      d = pfnet.conv1x1(d, blk.down.w1x1);
    end
    d = pfnet.batchnorm(d, blk.down.norm.mean, blk.down.norm.var, ...
                        blk.down.norm.gamma, blk.down.norm.beta);
    identity = d;
  else
    identity = x;
  end
  out = out + identity;
  y = max(0, out);
end
