function cfg = music_config()
%MUSIC_CONFIG  Every setting for the MIDI -> LSTM -> MIDI pipeline, in one place.
%
%   Edit the values below, then run (in this order):
%       step1_preprocess   read all MIDI files once  -> data\tokens.mat
%       step2_train        train the LSTM            -> checkpoints\*.mat
%       step3_generate     write new music           -> generated\*.mid / .wav / .png
%   or simply run_all.

% ======================================================================
% PATHS
% ======================================================================
cfg.midiFolder    = 'C:\path\to\your\midi\files';  % EDIT ME - searched recursively
cfg.projectDir    = fileparts(mfilename('fullpath'));
cfg.dataFile      = fullfile(cfg.projectDir, 'data', 'tokens.mat');
cfg.checkpointDir = fullfile(cfg.projectDir, 'checkpoints');
cfg.outputDir     = fullfile(cfg.projectDir, 'generated');

% ======================================================================
% QUICK TEST SWITCH
%   true  -> 200 files and a short training run, to check everything
%            works end to end (about 5-10 minutes)
%   false -> the whole dataset (~11,000 files)
% ======================================================================
cfg.quickTest = false;

% ======================================================================
% STEP 1 - PREPROCESSING
% ======================================================================
cfg.maxFiles       = Inf;     % Inf = every MIDI file found
cfg.useParallel    = true;    % use parfor if the Parallel Computing Toolbox is installed
cfg.forceReprocess = false;   % true = rebuild data\tokens.mat even if it exists
cfg.skipDrums      = true;    % ignore MIDI channel 10 (drum sounds are not pitches)
cfg.valFraction    = 0.02;    % share of pieces held out to measure over-fitting

% token vocabulary (changing these requires re-running step 1)
cfg.pitchRange = [21 108];                          % the 88 piano keys
cfg.stepSec    = 0.05;                              % timing grid: 50 ms
cfg.shiftSteps = [1 2 3 4 5 6 8 10 12 16 20 24 32 40];  % WAIT tokens, in grid steps (up to 2 s)
cfg.maxRestSec = 2;                                 % longer silences are shortened to this
cfg.durEdges   = [0.17 0.35 0.7 1.4];               % note-length classes (seconds) ...
cfg.durValues  = [0.12 0.25 0.5 1.0 2.0];           % ... and the length written for each

% ======================================================================
% STEP 2 - MODEL AND TRAINING
% ======================================================================
try
    cfg.useGPU = canUseGPU();                       % NVIDIA GPU + Parallel Computing Toolbox
catch
    cfg.useGPU = false;
end
if cfg.useGPU
    cfg.hiddenUnits   = 512;
    cfg.seqLength     = 128;
    cfg.miniBatchSize = 128;
else                                                % CPU: smaller so it finishes in hours, not days
    cfg.hiddenUnits   = 256;
    cfg.seqLength     = 64;
    cfg.miniBatchSize = 64;
end
cfg.embedDim            = 128;    % size of the learned token embedding
cfg.dropout             = 0.2;
cfg.numIterations       = 15000;  % one iteration = one mini-batch
cfg.learnRate           = 1e-3;
cfg.learnRateDropAt     = 0.7;    % after 70% of the iterations ...
cfg.learnRateDropFactor = 0.3;    % ... multiply the learning rate by this
cfg.gradientThreshold   = 1;      % gradient clipping, keeps LSTM training stable
cfg.printEvery          = 50;     % iterations between progress lines
cfg.validateEvery       = 500;    % iterations between validation checks
cfg.checkpointEvery     = 1000;   % iterations between saves
cfg.numValWindows       = 1024;   % validation windows evaluated each check
cfg.resume              = true;   % continue from checkpoints\music_lstm_latest.mat if present

% ======================================================================
% STEP 3 - GENERATION
% ======================================================================
cfg.temperatures        = [0.9 1.0 1.1];  % one piece per value
cfg.topK                = 20;             % sample only among the 20 most likely tokens
cfg.numTokensToGenerate = 1200;           % roughly 700 notes / 1-3 minutes of music
cfg.seedMidi            = '';             % '' = start from a random held-out piece,
                                          % or a path to your own .mid to continue it
cfg.includeSeed         = false;          % true = keep the seed at the start of the output
cfg.renderWav           = true;           % also write a .wav you can play anywhere

% ======================================================================
% QUICK TEST OVERRIDES (kept separate so a test never overwrites the real run)
% ======================================================================
if cfg.quickTest
    cfg.maxFiles        = 200;
    cfg.numIterations   = 400;
    cfg.printEvery      = 20;
    cfg.validateEvery   = 100;
    cfg.checkpointEvery = 200;
    cfg.numValWindows   = 256;
    cfg.numTokensToGenerate = 400;
    cfg.dataFile        = fullfile(cfg.projectDir, 'data', 'tokens_quicktest.mat');
    cfg.checkpointDir   = fullfile(cfg.projectDir, 'checkpoints_quicktest');
    cfg.outputDir       = fullfile(cfg.projectDir, 'generated_quicktest');
end
end
