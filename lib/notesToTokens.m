function tokens = notesToTokens(notes, vocab)
%NOTESTOTOKENS  Turn a note matrix into a column of int16 tokens (see makeVocab).
%
%   tokens = notesToTokens(notes, vocab)
%   notes: [pitch velocity startSec endSec channel], as from readMidiNotes.

tokens = zeros(0, 1, 'int16');
if isempty(notes)
    return
end

% fold notes outside the piano range back in by whole octaves
pitch = notes(:, 1);
low  = pitch < vocab.pitchMin;
pitch(low)  = pitch(low)  + 12 * ceil((vocab.pitchMin - pitch(low)) / 12);
high = pitch > vocab.pitchMax;
pitch(high) = pitch(high) - 12 * ceil((pitch(high) - vocab.pitchMax) / 12);

onset  = round(notes(:, 3) / vocab.stepSec);                 % onset in grid steps
durBin = 1 + sum((notes(:, 4) - notes(:, 3)) >= vocab.durEdges, 2);  % length class 1..numDur

% sort by onset, then pitch (low -> high), so a chord is always spelled the same way
[~, ord] = sortrows([onset, pitch]);
onset  = onset(ord);
pitch  = pitch(ord);
durBin = durBin(ord);

% drop doubled notes (same pitch at the same moment, common in multi-track files)
keep   = [true; diff(onset) ~= 0 | diff(pitch) ~= 0];
onset  = onset(keep);
pitch  = pitch(keep);
durBin = durBin(keep);

noteTok = (pitch - vocab.pitchMin) * vocab.numDur + durBin;
gaps    = min([0; diff(onset)], vocab.maxRestSteps);           % shorten very long silences

out = zeros(4 * numel(noteTok), 1);
n = 0;
shifts = vocab.shiftSteps;
for i = 1:numel(noteTok)
    g = gaps(i);
    while g > 0
        k = find(shifts <= g, 1, 'last');                      % largest wait that fits
        n = n + 1;
        out(n) = vocab.numNoteTokens + k;
        g = g - shifts(k);
    end
    n = n + 1;
    out(n) = noteTok(i);
end
tokens = int16(out(1:n));
end
