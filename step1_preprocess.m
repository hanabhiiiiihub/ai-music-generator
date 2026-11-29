%% STEP 1 - Read every MIDI file once and convert it to tokens
% Output: data\tokens.mat  (all pieces as one int16 token stream + bookkeeping)
%
% Run this once. Re-run it only if you change the dataset or the vocabulary
% settings in music_config.m (set cfg.forceReprocess = true, or delete the
% .mat file). 11,000 files take roughly 10-40 minutes depending on the PC;
% a parallel pool makes it several times faster.

clear; clc;
cfg = music_config();
libDir = fullfile(cfg.projectDir, 'lib');
addpath(libDir);

fprintf('========================================\n');
fprintf('STEP 1 - PREPROCESS MIDI FILES\n');
fprintf('========================================\n\n');

if isfile(cfg.dataFile) && ~cfg.forceReprocess
    fprintf('%s already exists - skipping preprocessing.\n', cfg.dataFile);
    fprintf('(Set cfg.forceReprocess = true in music_config.m to rebuild it.)\n\n');
    return
end

vocab = makeVocab(cfg);

%% ---------------------------------------------------------------- find files
assert(isfolder(cfg.midiFolder), ...
    'MIDI folder not found: %s\nEdit cfg.midiFolder in music_config.m', cfg.midiFolder);
files = [dir(fullfile(cfg.midiFolder, '**', '*.mid')); ...
         dir(fullfile(cfg.midiFolder, '**', '*.midi'))];
assert(~isempty(files), 'No .mid / .midi files found under %s', cfg.midiFolder);

fileNames = unique(fullfile({files.folder}, {files.name}));   % '*.mid' can also match '.midi'
fileNames = fileNames(:);
[~, baseNames] = cellfun(@fileparts, fileNames, 'UniformOutput', false);
fileNames = fileNames(~startsWith(baseNames, '._'));           % macOS junk files in some datasets
fprintf('Found %d MIDI files in %s\n', numel(fileNames), cfg.midiFolder);

if numel(fileNames) > cfg.maxFiles
    rng(1);
    fileNames = fileNames(sort(randperm(numel(fileNames), cfg.maxFiles)));
    fprintf('Using a random subset of %d files (cfg.maxFiles)\n', cfg.maxFiles);
end
nFiles = numel(fileNames);

%% ------------------------------------------------------- optional parallel pool
numWorkers = 0;                    % 0 = run the parfor loop below as a normal loop
if cfg.useParallel && license('test', 'Distrib_Computing_Toolbox') && ~isempty(ver('parallel'))
    try
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool;
        end
        wait(parfevalOnAll(pool, @addpath, 0, libDir));
        numWorkers = pool.NumWorkers;
        fprintf('Using a parallel pool with %d workers\n', numWorkers);
    catch err
        fprintf('Parallel pool not available (%s) - using one core.\n', err.message);
        numWorkers = 0;
    end
end

%% ------------------------------------------------------------- parse + tokenise
fprintf('\nReading files...\n');
fileTokens = cell(nFiles, 1);
ok         = false(nFiles, 1);
skipDrums  = cfg.skipDrums;
chunkSize  = 500;
tStart     = tic;
for c0 = 1:chunkSize:nFiles
    idx   = c0:min(c0 + chunkSize - 1, nFiles);
    names = fileNames(idx);
    tok   = cell(numel(idx), 1);
    good  = false(numel(idx), 1);
    parfor (j = 1:numel(idx), numWorkers)
        try
            t = notesToTokens(readMidiNotes(names{j}, skipDrums), vocab);
            tok{j}  = t;
            good(j) = ~isempty(t);
        catch
            tok{j}  = zeros(0, 1, 'int16');      % unreadable / corrupt file: skip it
            good(j) = false;
        end
    end
    fileTokens(idx) = tok;
    ok(idx) = good;

    done    = idx(end);
    elapsed = toc(tStart);
    fprintf('  %6d / %d files | %6d usable | %s elapsed | about %s left\n', ...
        done, nFiles, sum(ok(1:done)), fmtDuration(elapsed), ...
        fmtDuration(elapsed / done * (nFiles - done)));
end

nGood = sum(ok);
fprintf('\nRead %d of %d files in %s (%d skipped: corrupt or no notes)\n', ...
    nGood, nFiles, fmtDuration(toc(tStart)), nFiles - nGood);
if nGood < nFiles
    bad = fileNames(~ok);
    fprintf('  first skipped: %s\n', bad{1:min(3, end)});
end
assert(nGood >= 2, 'Fewer than 2 usable MIDI files - nothing to train on.');

%% ----------------------------------------------------- one stream + split + save
fileNames  = fileNames(ok);
fileTokens = fileTokens(ok);
fileLen    = cellfun(@numel, fileTokens);
fileStart  = [1; cumsum(fileLen(1:end-1)) + 1];
tokens     = vertcat(fileTokens{:});
clear fileTokens

rng(42);                                        % same split every time
nVal  = max(1, round(cfg.valFraction * nGood));
isVal = false(nGood, 1);
isVal(randperm(nGood, nVal)) = true;

numNotes = sum(tokens <= vocab.numNoteTokens);
fprintf('\nDataset summary\n');
fprintf('  pieces          : %d (train %d, validation %d)\n', nGood, nGood - nVal, nVal);
fprintf('  tokens          : %d (%d notes)\n', numel(tokens), numNotes);
fprintf('  tokens / piece  : %.0f on average\n', mean(fileLen));
fprintf('  vocabulary      : %d tokens\n', vocab.size);

dataDir = fileparts(cfg.dataFile);
if ~exist(dataDir, 'dir')
    mkdir(dataDir);
end
save(cfg.dataFile, 'tokens', 'fileStart', 'fileLen', 'fileNames', 'isVal', 'vocab', '-v7.3');
fprintf('\nSaved %s\nNext: run step2_train\n\n', cfg.dataFile);
