function vocab = makeVocab(cfg)
%MAKEVOCAB  Build the token vocabulary that turns music into integers.
%
%   Every note becomes ONE token meaning "play pitch P, holding it for length D".
%   The time between one note onset and the next becomes one or more WAIT
%   tokens. Notes that start together (a chord) follow each other with no
%   WAIT token between them, lowest pitch first.
%
%     ids 1 .. numNoteTokens          note tokens  (88 pitches x 5 lengths = 440)
%     ids numNoteTokens+1 .. size     wait tokens  (move time forward)
%
%   With the default settings the vocabulary has 454 tokens.

vocab.pitchMin      = cfg.pitchRange(1);
vocab.pitchMax      = cfg.pitchRange(2);
vocab.numPitch      = vocab.pitchMax - vocab.pitchMin + 1;
vocab.durEdges      = cfg.durEdges(:)';
vocab.durValues     = cfg.durValues(:)';
vocab.numDur        = numel(vocab.durValues);
vocab.stepSec       = cfg.stepSec;
vocab.shiftSteps    = sort(cfg.shiftSteps(:))';
vocab.numShift      = numel(vocab.shiftSteps);
vocab.maxRestSteps  = round(cfg.maxRestSec / cfg.stepSec);
vocab.numNoteTokens = vocab.numPitch * vocab.numDur;
vocab.size          = vocab.numNoteTokens + vocab.numShift;

assert(numel(vocab.durEdges) == vocab.numDur - 1, ...
    'cfg.durEdges must have exactly one value fewer than cfg.durValues.');
assert(vocab.shiftSteps(1) == 1, 'cfg.shiftSteps must contain 1.');
assert(vocab.size < 32767, 'Vocabulary too large for int16 tokens.');
end
