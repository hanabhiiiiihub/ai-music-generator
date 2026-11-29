%% STEP 3 - Generate new music with the trained LSTM
% Writes, for each temperature in music_config.m:
%   generated\pieceN_tempX_<time>.mid   open in Windows Media Player, VLC, MuseScore...
%   generated\pieceN_tempX_<time>.wav   plays anywhere (simple built-in synth)
%   generated\pieceN_tempX_<time>.png   piano-roll picture
% Can be run while step 2 is still unfinished, as soon as a checkpoint exists.

clear; clc; close all;
cfg = music_config();
addpath(fullfile(cfg.projectDir, 'lib'));

fprintf('========================================\n');
fprintf('STEP 3 - GENERATE MUSIC\n');
fprintf('========================================\n\n');

%% ------------------------------------------------------------- load model
bestFile   = fullfile(cfg.checkpointDir, 'music_lstm_best.mat');
latestFile = fullfile(cfg.checkpointDir, 'music_lstm_latest.mat');
if isfile(bestFile)
    modelFile = bestFile;
elseif isfile(latestFile)
    modelFile = latestFile;
else
    error('No trained model in %s - run step2_train first.', cfg.checkpointDir);
end
M = load(modelFile, 'net', 'vocab', 'cfg', 'iteration', 'bestVal');
net    = M.net;
vocab  = M.vocab;
ctxLen = M.cfg.seqLength;                  % the window length the model was trained on
fprintf('Model: %s\n  trained for %d iterations, validation loss %.3f\n', ...
    modelFile, M.iteration, M.bestVal);

if ~exist(cfg.outputDir, 'dir')
    mkdir(cfg.outputDir);
end

%% -------------------------------------------------------------------- seed
% The model needs some music to continue from. By default it starts from a
% random excerpt of a held-out piece (one it was not trained on).
if ~isempty(cfg.seedMidi)
    fixedSeed = notesToTokens(readMidiNotes(cfg.seedMidi, cfg.skipDrums), vocab);
    assert(~isempty(fixedSeed), 'No notes found in seed file %s', cfg.seedMidi);
    [~, fixedSeedName] = fileparts(cfg.seedMidi);
else
    assert(isfile(cfg.dataFile), 'Data file not found: %s - run step1_preprocess.', cfg.dataFile);
    D = load(cfg.dataFile, 'tokens', 'fileStart', 'fileLen', 'isVal', 'fileNames');
    candidates = find(D.isVal & D.fileLen > ctxLen);
    if isempty(candidates)
        candidates = find(D.fileLen > ctxLen);
    end
    assert(~isempty(candidates), 'No piece is long enough to use as a seed.');
end

stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));

%% ---------------------------------------------------------------- generate
for k = 1:numel(cfg.temperatures)
    temp = cfg.temperatures(k);

    if ~isempty(cfg.seedMidi)
        seedTok  = fixedSeed;
        seedName = fixedSeedName;
    else
        f = candidates(randi(numel(candidates)));
        s = D.fileStart(f) + randi(D.fileLen(f) - ctxLen) - 1;
        seedTok = D.tokens(s:s + ctxLen - 1);
        [~, seedName] = fileparts(D.fileNames{f});
    end
    fprintf('\nPiece %d/%d | temperature %.2f | top-%d | seed: %s\n', ...
        k, numel(cfg.temperatures), temp, cfg.topK, seedName);

    ctx    = double(seedTok(max(1, end - ctxLen + 1):end));
    ctx    = ctx(:)';                                  % row vector of token ids
    newTok = zeros(cfg.numTokensToGenerate, 1);
    tGen   = tic;
    for i = 1:cfg.numTokensToGenerate
        X = dlarray(oneHotTokens(ctx, vocab.size), 'CBT');
        Y = predict(net, X);
        p = double(gather(extractdata(Y(:, 1, end))));  % probabilities of the next token
        tok = sampleToken(p, temp, cfg.topK);
        newTok(i) = tok;
        ctx = [ctx(max(1, end - ctxLen + 2):end), tok]; % slide the window
        if mod(i, 200) == 0
            fprintf('  %d / %d tokens\n', i, cfg.numTokensToGenerate);
        end
    end
    fprintf('  done in %s\n', fmtDuration(toc(tGen)));

    if cfg.includeSeed
        allTok = [double(seedTok(:)); newTok];
    else
        allTok = newTok;
    end
    notes = tokensToNotes(allTok, vocab, 80);
    if isempty(notes)
        fprintf('  the model produced no notes this time - try a higher temperature.\n');
        continue
    end
    notes(:, 2) = min(127, max(1, round(80 + 8 * randn(size(notes, 1), 1))));   % gentle dynamics

    base    = sprintf('piece%d_temp%.1f_%s', k, temp, stamp);
    midFile = fullfile(cfg.outputDir, [base '.mid']);
    writeNotesMidi(notes, midFile);

    fig = plotPianoRoll(notes, sprintf('Generated piece %d - temperature %.1f', k, temp), 'off');
    saveas(fig, fullfile(cfg.outputDir, [base '.png']));
    close(fig);

    if cfg.renderWav
        fs = 22050;
        audiowrite(fullfile(cfg.outputDir, [base '.wav']), renderNotesAudio(notes, fs), fs);
    end

    % quick sanity statistics (a collapsed model shows 1-2 distinct pitches
    % and a huge "longest repeat")
    pseq    = notes(:, 1);
    change  = [true; diff(pseq) ~= 0];
    runLen  = diff([find(change); numel(pseq) + 1]);
    fprintf('  saved %s\n', midFile);
    fprintf('  %d notes | %.1f s | range %s-%s | %d distinct pitches | longest same-note repeat %d\n', ...
        size(notes, 1), max(notes(:, 4)), noteName(min(pseq)), noteName(max(pseq)), ...
        numel(unique(pseq)), max(runLen));
end

fprintf('\nAll files are in %s\n', cfg.outputDir);
fprintf('Double-click a .wav or .mid file to listen.\n\n');

%% ======================================================================
function s = noteName(p)
names = {'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'};
s = sprintf('%s%d', names{mod(p, 12) + 1}, floor(p / 12) - 1);
end
