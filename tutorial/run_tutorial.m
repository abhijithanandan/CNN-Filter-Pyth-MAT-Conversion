% PRE-DEFINED FILTER NETWORK: a hands-on tutorial in MATLAB
%
% This script shows how a convolutional network can classify handwritten digits
% using filters that are DESIGNED, not learned, and a classifier that is solved
% in one step with no training. It is based on the paper "Convolutional Neural
% Networks Do Work with Pre-Defined Filters" (Linse, Barth and Martinetz, 2023).
%
% How to use it:
%   - To just run it: open this tutorial folder in MATLAB and type  run_tutorial
%   - To step through it as a notebook: in MATLAB, Save As a Live Script (.mlx).
%     The %% lines below become sections you can run one at a time.
%
% It needs no toolboxes (so it also runs in GNU Octave), no Python, and no
% downloads: the digits are bundled in data/mnist_small.mat. Run it from inside
% this folder. Figures are saved as PNGs in figures/ and shown on screen when a
% display is available.

% Draw on-screen figures only when a display is available (so it also runs on a
% plain server); the PNGs are written either way.
display_ok = true;
if exist('OCTAVE_VERSION', 'builtin'), display_ok = ~isempty(getenv('DISPLAY')); end
if ~exist('figures', 'dir'), mkdir('figures'); end

%% Step 1: Load the digits
% A small set of handwritten digits, 28x28 pixels, ten classes (digits 0 to 9).
d = load('data/mnist_small.mat');
Xtrain = double(d.Xtrain) / 255;     % scale pixels to [0,1]
Xtest  = double(d.Xtest)  / 255;
ytrain = d.ytrain;                   % class k means digit k-1
ytest  = d.ytest;
fprintf('Loaded %d training and %d test digits (28x28, 10 classes).\n', ...
        size(Xtrain, 3), size(Xtest, 3));
show_save(montage_image(upscale(Xtrain(:, :, 1:16), 3), 8, 2), 'example digits', ...
          'figures/example_digits.png', display_ok);

%% Step 2: Build the predefined filters and look at them
% Instead of learning the convolution filters, we build them: oriented edge
% detectors at eight orientations. They are designed by hand and never trained.
bank = make_filters(5, 8);
fprintf('Built a fixed bank of %d oriented edge filters (no training).\n', ...
        size(bank, 3));
show_save(montage_image(upscale(bank, 8), 8, 2), 'predefined filters', ...
          'figures/filters.png', display_ok);

%% Step 3: See what the filters extract from one digit
% Each filter lights up where the digit has an edge at that filter's orientation.
img = Xtrain(:, :, 1);
K = size(bank, 3);
maps = zeros(28, 28, K);
for i = 1:K
  maps(:, :, i) = max(0, conv2(img, rot90(bank(:, :, i), 2), 'same'));
end
show_save(montage_image(upscale(maps, 2), 8, 2), ...
          sprintf('feature maps for a digit %d', ytrain(1) - 1), ...
          'figures/feature_maps.png', display_ok);

%% Step 4: Turn every image into a feature vector
% For each digit: convolve with every filter, keep positive responses (ReLU),
% shrink each response map by max-pooling, and stack the numbers into a vector.
fprintf('Extracting features for all digits ...\n');
t = tic;
Ftrain = pfn_features(Xtrain, bank);
Ftest  = pfn_features(Xtest, bank);
fprintf('Done in %.1f s. Each digit is now a %d-number feature vector.\n', ...
        toc(t), size(Ftrain, 2));

%% Step 5: Solve the classifier in one step, and test it
% No training: standardise the features, write the labels as one-hot columns, and
% solve one least-squares system with the pseudo-inverse. That single solve is
% the classifier.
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

%% Step 6: How much do the predefined filters help?
% The paper's point. Same pseudo-inverse classifier, on the raw pixels (no
% filters) versus on the predefined-filter features.
Fraw_tr = reshape(Xtrain, 28 * 28, []).';
Fraw_te = reshape(Xtest,  28 * 28, []).';
raw_model = pinv_classify('fit', Fraw_tr, ytrain, 1e-2);
acc_raw = mean(pinv_classify('predict', raw_model, Fraw_te) == ytest);
fprintf('\n[1] Do the predefined filters help? (same classifier, with vs without them)\n');
fprintf('  raw pixels:                 %.2f%%\n', 100 * acc_raw);
fprintf('  predefined-filter features: %.2f%%\n', 100 * acc);
fprintf('  the filters add about %.0f points.\n', 100 * (acc - acc_raw));

%% Step 7: Is the pseudo-inverse doing the learning?
% The features are fixed (nothing in the network was trained). With RANDOM output
% weights the network is at chance. The pseudo-inverse solves the output layer in
% one closed-form step, no training, and that single solve is what makes it work.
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

%% Step 8: Would training the classifier do better?
% The pseudo-inverse avoids training entirely. Gradient descent (the usual way to
% train) reaches a bit higher on the same features, but only after many
% iterations. This is the accuracy you trade away to skip backpropagation.
tr_model = softmax_classify('fit', Ftrain, ytrain);
acc_trained = mean(softmax_classify('predict', tr_model, Ftest) == ytest);
fprintf('\n[3] Would training do better? (same features, two ways to set the output)\n');
fprintf('  pseudo-inverse (one solve, no training): %.2f%%\n', 100 * acc);
fprintf('  trained by gradient descent (iterative): %.2f%%\n', 100 * acc_trained);
fprintf('  training adds about %.0f points, the price of the closed-form shortcut.\n', ...
        100 * (acc_trained - acc));

%% Step 9: Show a few predictions
samp = round(linspace(1, size(Xtest, 3), 16));
show_save(montage_image(upscale(Xtest(:, :, samp), 3), 8, 2), ...
          'example test digits', 'figures/predictions.png', display_ok);
fprintf('\nPredictions for the shown test digits (left to right, top to bottom):\n');
fprintf('  predicted: %s\n', sprintf('%d ', pred(samp) - 1));
fprintf('  true:      %s\n', sprintf('%d ', ytest(samp) - 1));
fprintf('\nDone. Figures saved in the figures/ folder.\n');
