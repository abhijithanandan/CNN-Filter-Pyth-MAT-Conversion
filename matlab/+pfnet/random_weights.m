function W = random_weights(cfg, n_channels_in)
% RANDOM_WEIGHTS  Build an untrained (random) weight struct for pfnet_forward.
%   W = RANDOM_WEIGHTS(cfg, n_channels_in) returns weights matching the channel
%   layout of the config, with the 1x1 convolution weights drawn from a Kaiming
%   normal initialization and every BatchNorm set to the identity
%   (mean 0, var 1, gamma 1, beta 0). The predefined n x n filters are NOT stored
%   here; pfnet_forward regenerates them from the config.
%
%   This lets the full PFNet run with NO training at all: predefined filters
%   (fixed) plus random 1x1 projections, classified afterwards by a pseudo-inverse
%   readout. It demonstrates the architecture; it is not a trained model.
  if nargin < 2, n_channels_in = 3; end
  bn = @(C) struct('mean', zeros(C, 1), 'var', ones(C, 1), ...
                   'gamma', ones(C, 1), 'beta', zeros(C, 1));
  kaiming = @(out, in) randn(out, in) * sqrt(2 / in);

  % stem PFM: predefined depthwise (n_channels_in * f) then 1x1 to 64 channels
  start_out = 64;
  mid = n_channels_in * cfg.start.f;
  W.conv1 = struct('norm1', bn(mid), 'w1x1', kaiming(start_out, mid), ...
                   'norm2', bn(start_out));

  in_ch = start_out;
  W.layers = {};
  for li = 1:numel(cfg.blocks)
    bc = cfg.blocks{li};
    out_ch = 64 * 2^(li - 1);
    blocks = {};
    for bi = 1:bc.n_blocks
      if bi == 1, bin = in_ch; stride = bc.stride; else, bin = out_ch; stride = 1; end
      e = struct();
      % PFM 1: predefined depthwise (bin * f) then 1x1 bin*f -> out_ch
      e.pfm1 = struct('norm1', bn(bin * bc.f), ...
                      'w1x1', kaiming(out_ch, bin * bc.f), 'norm2', bn(out_ch));
      % PFM 2: predefined depthwise (out_ch * f) then 1x1 out_ch*f -> out_ch
      e.pfm2 = struct('norm1', bn(out_ch * bc.f), ...
                      'w1x1', kaiming(out_ch, out_ch * bc.f), 'norm2', bn(out_ch));
      % downsample on the skip path when the block changes shape
      if stride > 1 || bin ~= out_ch
        e.down_w1x1 = kaiming(out_ch, bin);
        e.down_norm = bn(out_ch);
        e.down_stride = stride;
      end
      blocks{end + 1} = e;   %#ok<AGROW>
    end
    W.layers{li} = struct('blocks', {blocks});
    in_ch = out_ch;
  end
end
