function out = pinv_readout(mode, varargin)
  switch mode
    case 'fit'
      F = varargin{1}; Y = varargin{2};
      lambda = 0; if numel(varargin) >= 3, lambda = varargin{3}; end
      Fb = [F, ones(size(F, 1), 1)];
      if lambda > 0
        D = size(Fb, 2);
        out = (Fb.' * Fb + lambda * eye(D)) \ (Fb.' * Y);
      else
        out = pinv(Fb) * Y;
      end
    case 'predict'
      Wr = varargin{1}; F = varargin{2};
      Fb = [F, ones(size(F, 1), 1)];
      [~, idx] = max(Fb * Wr, [], 2);
      out = idx;
    otherwise
      error('pinv_readout: unknown mode %s', mode);
  end
end
