function feat = pfnet_forward(x, W, cfg)
  % stem PFM
  scfg = struct('k', cfg.start.k, 'f', cfg.start.f, 'stride', cfg.start.stride, ...
                'filter_mode', cfg.start.filter_mode, 'n_angles', cfg.start.n_angles);
  x = pfnet.predefined_filter_module(x, W.conv1, scfg);
  x = max(0, x);
  x = pfnet.maxpool(x, 3, 2, 1);
  % stages
  for li = 1:numel(cfg.blocks)
    bc = cfg.blocks{li};
    layerW = W.layers{li};
    for bi = 1:numel(layerW.blocks)
      e = layerW.blocks{bi};
      if bi == 1, stride = bc.stride; else, stride = 1; end
      cfg1 = struct('k', bc.k, 'f', bc.f, 'stride', stride, ...
                    'filter_mode', bc.filter_mode_1, 'n_angles', bc.n_angles);
      cfg2 = struct('k', bc.k, 'f', bc.f, 'stride', 1, ...
                    'filter_mode', bc.filter_mode_2, 'n_angles', bc.n_angles);
      blk = struct('pfm1', e.pfm1, 'cfg1', cfg1, 'pfm2', e.pfm2, 'cfg2', cfg2);
      if isfield(e, 'down_w1x1')
        blk.down = struct('w1x1', e.down_w1x1, 'norm', e.down_norm, ...
                          'smooth', true, 'stride', double(e.down_stride));
      end
      x = pfnet.double_pfm(x, blk);
    end
  end
  feat = pfnet.global_avg_pool(x);
end
