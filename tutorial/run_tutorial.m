function run_tutorial()
% RUN_TUTORIAL  A hands-on tour of a pre-defined filter network in MATLAB.
%
%   This script shows how a convolutional network can classify handwritten
%   digits using filters that are DESIGNED, not learned, and a classifier that
%   is solved in one step (no training loop). It is based on the paper
%   "Convolutional Neural Networks Do Work with Pre-Defined Filters"
%   (Linse, Barth and Martinetz, IJCNN 2023).
%
%   Just run:  run_tutorial
%
%   Written in standard MATLAB with no toolboxes, so it also runs in GNU Octave
%   (which is how this version was checked). It uses the small digit set bundled
%   in data/mnist_small.mat. Pictures are saved as PNGs in the figures/ folder,
%   and also shown on screen if a display is available.

  here = fileparts(mfilename('fullpath'));
  addpath(here);
  fig_dir = fullfile(here, 'figures');
  if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

  display_ok = true;
  if exist('OCTAVE_VERSION', 'builtin'), display_ok = ~isempty(getenv('DISPLAY')); end

  % ----- Step 1: load the digits ----------------------------------------------
  d = load(fullfile(here, 'data', 'mnist_small.mat'));
  Xtrain = double(d.Xtrain) / 255;     % scale pixels to [0,1]
  Xtest  = double(d.Xtest)  / 255;
  ytrain = d.ytrain;                   % class k means digit k-1
  ytest  = d.ytest;
  fprintf('Loaded %d training and %d test digits (28x28, 10 classes).\n', ...
          size(Xtrain, 3), size(Xtest, 3));

  examples = Xtrain(:, :, 1:16);
  show_save(montage_image(upscale(examples, 3), 8, 2), 'example digits', ...
            fullfile(fig_dir, 'example_digits.png'), display_ok);

  % ----- Step 2: build and look at the predefined filters ---------------------
  bank = make_filters(5, 8);           % 5x5 oriented edge filters, 8 orientations
  fprintf('Built a fixed bank of %d oriented edge filters (no training).\n', ...
          size(bank, 3));
  show_save(montage_image(upscale(bank, 8), 8, 2), 'predefined filters', ...
            fullfile(fig_dir, 'filters.png'), display_ok);

  % ----- Step 3: see what the filters extract from one digit ------------------
  img = Xtrain(:, :, 1);
  K = size(bank, 3);
  maps = zeros(28, 28, K);
  for i = 1:K
    maps(:, :, i) = max(0, conv2(img, rot90(bank(:, :, i), 2), 'same'));
  end
  show_save(montage_image(upscale(maps, 2), 8, 2), ...
            sprintf('feature maps for a digit %d', ytrain(1) - 1), ...
            fullfile(fig_dir, 'feature_maps.png'), display_ok);

  % ----- Step 4: turn every image into a feature vector -----------------------
  fprintf('Extracting features for all digits ...\n');
  t = tic;
  Ftrain = pfn_features(Xtrain, bank);
  Ftest  = pfn_features(Xtest, bank);
  fprintf('Done in %.1f s. Each digit is now a %d-number feature vector.\n', ...
          toc(t), size(Ftrain, 2));

  % ----- Step 5: solve the classifier in one step and test it -----------------
  model = pinv_classify('fit', Ftrain, ytrain, 1e-2);
  pred  = pinv_classify('predict', model, Ftest);
  acc = mean(pred == ytest);
  fprintf('\nTest accuracy: %.2f%%  (no training, just one pseudo-inverse solve)\n', ...
          100 * acc);

  C = 10;
  conf = zeros(C, C);
  for i = 1:numel(ytest), conf(ytest(i), pred(i)) = conf(ytest(i), pred(i)) + 1; end
  fprintf('\nConfusion matrix (rows = true digit 0..9, cols = predicted):\n');
  fprintf('      %s\n', sprintf('%4d', 0:9));
  for r = 1:C, fprintf('  %d:  %s\n', r - 1, sprintf('%4d', conf(r, :))); end

  % ===== Three things to understand: what does each part buy us? ==============

  % ----- Step 6: how much do the predefined filters help? ---------------------
  % The paper's point: the DESIGNED filters do real work. Same pseudo-inverse
  % classifier, on the raw pixels (no filters) vs on the predefined-filter features.
  Fraw_tr = reshape(Xtrain, 28 * 28, []).';
  Fraw_te = reshape(Xtest,  28 * 28, []).';
  raw_model = pinv_classify('fit', Fraw_tr, ytrain, 1e-2);
  acc_raw = mean(pinv_classify('predict', raw_model, Fraw_te) == ytest);
  fprintf('\n[1] Do the predefined filters help? (same classifier, with vs without them)\n');
  fprintf('  raw pixels:                 %.2f%%\n', 100 * acc_raw);
  fprintf('  predefined-filter features: %.2f%%\n', 100 * acc);
  fprintf('  the filters add about %.0f points.\n', 100 * (acc - acc_raw));

  % ----- Step 7: the pseudo-inverse is what does the learning -----------------
  % The features are fixed (nothing in the network was trained). With RANDOM
  % output weights the network classifies at chance. The pseudo-inverse solves
  % the output layer in one closed-form step, with no training, and that single
  % solve is what makes it work.
  mu = mean(Ftrain, 1); sd = std(Ftrain, 0, 1); sd(sd == 0) = 1;
  Zte = [(Ftest - mu) ./ sd, ones(size(Ftest, 1), 1)];
  rng(1); rand_W = randn(size(Zte, 2), C);
  [~, pred_rand] = max(Zte * rand_W, [], 2);
  acc_rand = mean(pred_rand == ytest);
  fprintf('\n[2] Is the pseudo-inverse doing the work? (same fixed features)\n');
  fprintf('  random output weights (no solve): %.2f%%\n', 100 * acc_rand);
  fprintf('  pseudo-inverse output (one solve): %.2f%%\n', 100 * acc);
  fprintf('  the single closed-form solve adds about %.0f points, with no training at all.\n', ...
          100 * (acc - acc_rand));

  % ----- Step 8: would training the classifier do better? ---------------------
  % The pseudo-inverse avoids training entirely. Gradient descent (the usual way
  % to train) reaches a bit higher on the same features, but only after many
  % iterations. This is the accuracy you trade away to skip backpropagation.
  tr_model = softmax_classify('fit', Ftrain, ytrain);
  acc_trained = mean(softmax_classify('predict', tr_model, Ftest) == ytest);
  fprintf('\n[3] Would training do better? (same features, two ways to set the output)\n');
  fprintf('  pseudo-inverse (one solve, no training): %.2f%%\n', 100 * acc);
  fprintf('  trained by gradient descent (iterative): %.2f%%\n', 100 * acc_trained);
  fprintf('  training adds about %.0f points, the price of the closed-form shortcut.\n', ...
          100 * (acc_trained - acc));

  % ----- Step 9: show a few predictions ---------------------------------------
  samp = round(linspace(1, size(Xtest, 3), 16));
  show_save(montage_image(upscale(Xtest(:, :, samp), 3), 8, 2), ...
            'example test digits', fullfile(fig_dir, 'predictions.png'), display_ok);
  fprintf('\nPredictions for the shown test digits (left to right, top to bottom):\n');
  fprintf('  predicted: %s\n', sprintf('%d ', pred(samp) - 1));
  fprintf('  true:      %s\n', sprintf('%d ', ytest(samp) - 1));
  fprintf('\nFigures saved in %s\n', fig_dir);
end


function Y = upscale(stack, f)
% Enlarge each slice by an integer factor f (nearest neighbour) for display.
  [H, W, K] = size(stack);
  Y = zeros(H * f, W * f, K);
  for i = 1:K, Y(:, :, i) = kron(stack(:, :, i), ones(f, f)); end
end


function show_save(M, ttl, png_path, display_ok)
% Save a montage image as a PNG, and show it on screen if possible.
  imwrite(uint8(255 * M), png_path);
  if display_ok
    figure('Name', ttl);
    imagesc(M); axis image off; colormap(gray); title(ttl);
  end
end
