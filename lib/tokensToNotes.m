function notes = tokensToNotes(tokens, vocab, velocity)
%TOKENSTONOTES  Inverse of notesToTokens.
%
%   notes = tokensToNotes(tokens, vocab)
%   notes = tokensToNotes(tokens, vocab, velocity)      (default velocity 80)
%
%   Returns [pitch velocity startSec endSec channel], sorted by start time.

if nargin < 3
    velocity = 80;
end
tokens = double(tokens(:));
notes  = zeros(numel(tokens), 5);
n = 0;
step = 0;            % current time in grid steps
pendingWait = 0;     % wait accumulated since the last note
for i = 1:numel(tokens)
    t = tokens(i);
    if t > vocab.numNoteTokens && t <= vocab.size                % wait token
        pendingWait = pendingWait + vocab.shiftSteps(t - vocab.numNoteTokens);
    elseif t >= 1 && t <= vocab.numNoteTokens                    % note token
        step = step + min(pendingWait, vocab.maxRestSteps);
        pendingWait = 0;
        idx      = t - 1;
        pitch    = vocab.pitchMin + floor(idx / vocab.numDur);
        durBin   = mod(idx, vocab.numDur) + 1;
        startSec = step * vocab.stepSec;
        n = n + 1;
        notes(n, :) = [pitch, velocity, startSec, startSec + vocab.durValues(durBin), 0];
    end
end
notes = notes(1:n, :);
if n == 0
    return
end

% a key cannot be held twice: if the same pitch starts again before the
% previous one has ended, end the previous one at that moment
notes = sortrows(notes, [1 3]);
same  = notes(1:end-1, 1) == notes(2:end, 1) & notes(1:end-1, 4) > notes(2:end, 3);
notes([same; false], 4) = notes([false; same], 3);
notes = notes(notes(:, 4) - notes(:, 3) > 1e-6, :);
notes = sortrows(notes, [3 1]);
end
