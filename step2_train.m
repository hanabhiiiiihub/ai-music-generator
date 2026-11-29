%% STEP 2 - Train the LSTM to predict the next token
% Custom training loop: each mini-batch is a set of random windows cut from
% the token stream on the fly, so the whole 11,000-file dataset is used
% without ever building a huge cell array (that is what runs a 16 GB PC out
% of memory).
%
% You can stop at any time with Ctrl+C. Running this script again resumes
% from the last checkpoint (cfg.resume = true). step3_generate can be run
% whenever a checkpoint exists, even before training has finished.
%
% Needs: Deep Learning Toolbox, MATLAB R2021a or newer.

clear; clc; close all;
cfg = music_config();
addpath(fullfile(cfg.projectDir, 'lib'));

fprintf('========================================\n');
fprintf('STEP 2 - TRAIN THE LSTM\n');
fprintf('========================================\n\n');

assert(~isempty(ver('nnet')), 'This script needs the Deep Learning Toolbox.');
assert(isfile(cfg.dataFile), 'Data file not found: %s\nRun step1_preprocess first.', cfg.dataFile);

%% ------------------------------------------------------------------- data
fprintf('Loading %s ...\n', cfg.dataFile);
D = load(cfg.dataFile, 'tokens', 'fileStart', 'fileLen', 'isVal', 'vocab');
tokens = D.tokens;
vocab  = D.vocab;
V = vocab.size;
L = cfg.seqLength;
B = cfg.miniBatchSize;

trainStarts = windowStarts(D.fileStart, D.fileLen, L, ~D.isVal);
valStarts   = windowStarts(D.fileStart, D.fileLen, L,  D.isVal);
assert(~isempty(trainStarts), 'No training piece is longer than cfg.seqLength (%d tokens).', L);
nVal       = min(numel(valStarts), cfg.numValWindows);
valWindows = valStarts(round(linspace(1, numel(valStarts), nVal)));   % fixed set, so checks are comparable

% Loss of a model that ignores the music so far and only knows how common
% each token is. A network stuck at this level just repeats the most common
% note - exactly what happened with note 62 in the old Generated_Melody.csv.
% A working model must get clearly below this line.
counts = accumarray(double(tokens), 1, [V, 1]);
pUni   = counts(counts > 0) / sum(counts);
baselineLoss = -sum(pUni .* log(pUni));

fprintf('  training windows   : %d\n', numel(trainStarts));
fprintf('  validation windows : %d\n', nVal);
fprintf('  vocabulary         : %d tokens\n', V);
fprintf('  loss of a random guess              : %.2f\n', log(V));
fprintf('  loss of "only knows note frequency" : %.2f  <- must beat this\n\n', baselineLoss);

%% ------------------------------------------------------------------ model
layers = [
    sequenceInputLayer(V, 'Name', 'tokens')                      % one-hot tokens
    fullyConnectedLayer(cfg.embedDim, 'Name', 'embedding')       % learned token embedding
    lstmLayer(cfg.hiddenUnits, 'OutputMode', 'sequence', 'Name', 'lstm1')
    dropoutLayer(cfg.dropout, 'Name', 'drop1')
    lstmLayer(cfg.hiddenUnits, 'OutputMode', 'sequence', 'Name', 'lstm2')
    dropoutLayer(cfg.dropout, 'Name', 'drop2')
    fullyConnectedLayer(V, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')];
net = dlnetwork(layers);

if ~exist(cfg.checkpointDir, 'dir')
    mkdir(cfg.checkpointDir);
end
latestFile = fullfile(cfg.checkpointDir, 'music_lstm_latest.mat');
bestFile   = fullfile(cfg.checkpointDir, 'music_lstm_best.mat');

startIter = 1;
avgG      = [];
avgSqG    = [];
bestVal   = Inf;
history   = struct('iter', zeros(1, 0), 'loss', zeros(1, 0), ...
                   'valIter', zeros(1, 0), 'valLoss', zeros(1, 0));
if cfg.resume && isfile(latestFile)
    R = load(latestFile);
    if R.vocab.size == V && R.cfg.hiddenUnits == cfg.hiddenUnits && R.cfg.embedDim == cfg.embedDim
        net = R.net;  avgG = R.avgG;  avgSqG = R.avgSqG;
        history = R.history;  bestVal = R.bestVal;
        startIter = R.iteration + 1;
        fprintf('Resuming from checkpoint at iteration %d\n', R.iteration);
    else
        warning('Checkpoint does not match the current settings - starting from scratch.');
    end
    clear R
end

numParams = sum(cellfun(@numel, net.Learnables.Value));
if cfg.useGPU
    device = 'GPU';
else
    device = 'CPU';
end
fprintf('Model: %d x LSTM(%d), %.1f M parameters, training on %s\n', ...
    2, cfg.hiddenUnits, numParams / 1e6, device);
fprintf('Batch %d windows x %d tokens, %d iterations\n\n', B, L, cfg.numIterations);

if startIter > cfg.numIterations
    fprintf('Already trained for %d iterations. Increase cfg.numIterations to train more.\n', ...
        cfg.numIterations);
    fprintf('Next: run step3_generate\n');
    return
end

%% ---------------------------------------------------------- progress plot
fig = figure('Name', 'Music LSTM training', 'Color', 'w');
ax  = axes(fig);
hold(ax, 'on');
grid(ax, 'on');
hTrain = animatedline(ax, 'Color', [0 0.447 0.741], 'LineWidth', 1.2);
hVal   = animatedline(ax, 'Color', [0.85 0.325 0.098], 'LineWidth', 1.5, 'Marker', 'o');
yline(ax, baselineLoss, '--', 'note-frequency baseline');
xlabel(ax, 'Iteration');
ylabel(ax, 'Loss per token (lower is better)');
title(ax, 'Training progress (Ctrl+C to stop, re-run to resume)');
legend(ax, [hTrain, hVal], {'training (smoothed)', 'validation'}, 'Location', 'northeast');
if ~isempty(history.iter)
    addpoints(hTrain, history.iter, movmean(history.loss, 50));
    smoothLoss = mean(history.loss(max(1, end - 49):end));
else
    smoothLoss = NaN;
end
if ~isempty(history.valIter)
    addpoints(hVal, history.valIter, history.valLoss);
end
drawnow;

%% ---------------------------------------------------------- training loop
tLoop = tic;
itersDone = 0;
for iter = startIter:cfg.numIterations
    lr = cfg.learnRate;
    if iter > cfg.learnRateDropAt * cfg.numIterations
        lr = lr * cfg.learnRateDropFactor;
    end

    % random windows -> one-hot mini-batch
    s = trainStarts(randi(numel(trainStarts), B, 1));
    [X, T] = windowsToOneHot(tokens, s, L, V);
    if cfg.useGPU
        X = gpuArray(X);
        T = gpuArray(T);
    end
    X = dlarray(X, 'CBT');
    T = dlarray(T, 'CBT');

    [loss, gradients] = dlfeval(@modelLoss, net, X, T);
    gradients = dlupdate(@(g) thresholdL2Norm(g, cfg.gradientThreshold), gradients);
    [net, avgG, avgSqG] = adamupdate(net, gradients, avgG, avgSqG, iter, lr);

    lossValue = double(gather(extractdata(loss)));
    if isnan(smoothLoss)
        smoothLoss = lossValue;
    else
        smoothLoss = 0.98 * smoothLoss + 0.02 * lossValue;
    end
    history.iter(end + 1) = iter;
    history.loss(end + 1) = lossValue;
    itersDone = itersDone + 1;

    if mod(iter, 10) == 0
        addpoints(hTrain, iter, smoothLoss);
        drawnow limitrate;
    end
    if mod(iter, cfg.printEvery) == 0 || iter == startIter
        secPerIter = toc(tLoop) / itersDone;
        fprintf('iter %6d/%d | loss %.3f (smoothed %.3f) | lr %.1e | %.2f s/iter | about %s left\n', ...
            iter, cfg.numIterations, lossValue, smoothLoss, lr, secPerIter, ...
            fmtDuration(secPerIter * (cfg.numIterations - iter)));
    end

    if mod(iter, cfg.validateEvery) == 0 || iter == cfg.numIterations
        valLoss = evaluateLoss(net, tokens, valWindows, B, L, V, cfg.useGPU);
        if isnan(valLoss)
            valLoss = smoothLoss;                    % no validation pieces: track training loss
        end
        history.valIter(end + 1) = iter;
        history.valLoss(end + 1) = valLoss;
        addpoints(hVal, iter, valLoss);
        drawnow limitrate;
        fprintf('   validation loss %.3f   (baseline %.3f)\n', valLoss, baselineLoss);
        if valLoss < bestVal
            bestVal = valLoss;
            saveCheckpoint(bestFile, net, avgG, avgSqG, vocab, cfg, iter, history, bestVal);
            fprintf('   new best model saved -> %s\n', bestFile);
        end
    end

    if mod(iter, cfg.checkpointEvery) == 0 || iter == cfg.numIterations
        saveCheckpoint(latestFile, net, avgG, avgSqG, vocab, cfg, iter, history, bestVal);
    end
end

fprintf('\nTraining finished in %s.\n', fmtDuration(toc(tLoop)));
fprintf('Best validation loss %.3f (note-frequency baseline %.3f).\n', bestVal, baselineLoss);
fprintf('Next: run step3_generate\n\n');

%% ======================================================================
%  LOCAL FUNCTIONS
%  ======================================================================
function [loss, gradients] = modelLoss(net, X, T)
Y = forward(net, X);
loss = tokenLoss(Y, T);
gradients = dlgradient(loss, net.Learnables);
end

function loss = tokenLoss(Y, T)
% average negative log-likelihood of the correct next token
numTokens = size(Y, 2) * size(Y, 3);
loss = -sum(sum(sum(T .* log(Y + 1e-8), 1), 2), 3) / numTokens;
end

function g = thresholdL2Norm(g, threshold)
gNorm = sqrt(sum(g(:) .^ 2));
if gNorm > threshold
    g = g * (threshold / gNorm);
end
end

function valLoss = evaluateLoss(net, tokens, windows, B, L, V, useGPU)
if isempty(windows)
    valLoss = NaN;
    return
end
total = 0;
for k = 1:B:numel(windows)
    s = windows(k:min(k + B - 1, numel(windows)));
    [X, T] = windowsToOneHot(tokens, s, L, V);
    if useGPU
        X = gpuArray(X);
        T = gpuArray(T);
    end
    Y = predict(net, dlarray(X, 'CBT'));
    T = dlarray(T, 'CBT');
    nll = -sum(sum(sum(T .* log(Y + 1e-8), 1), 2), 3);
    total = total + double(gather(extractdata(nll)));
end
valLoss = total / (numel(windows) * L);
end

function saveCheckpoint(file, net, avgG, avgSqG, vocab, cfg, iteration, history, bestVal) %#ok<INUSD>
if cfg.useGPU                                    % move off the GPU so the file loads anywhere
    net    = dlupdate(@toCPU, net);
    avgG   = dlupdate(@toCPU, avgG);
    avgSqG = dlupdate(@toCPU, avgSqG);
end
tmp = [file(1:end-4) '_saving.mat'];             % write then rename: Ctrl+C can't corrupt it
save(tmp, 'net', 'avgG', 'avgSqG', 'vocab', 'cfg', 'iteration', 'history', 'bestVal');
movefile(tmp, file, 'f');
end

function x = toCPU(x)
if isa(x, 'dlarray')
    x = dlarray(gather(extractdata(x)));
else
    x = gather(x);
end
end
