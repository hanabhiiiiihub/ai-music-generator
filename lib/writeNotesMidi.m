function writeNotesMidi(notes, filename, program)
%WRITENOTESMIDI  Write notes to a standard .mid file that any player can open.
%
%   writeNotesMidi(notes, filename)            piano (General MIDI program 0)
%   writeNotesMidi(notes, filename, program)   any General MIDI instrument 0-127
%
%   notes: [pitch velocity startSec endSec channel]
%   Writes a single-track (format 0) file at 120 BPM, 480 ticks per quarter.
%   (Replaces matrix2midi + writemidi, which need a struct, not a matrix.)

if nargin < 3
    program = 0;
end
tpq          = 480;
usPerQuarter = 500000;                         % 120 BPM
ticksPerSec  = tpq * 1e6 / usPerQuarter;       % 960 ticks per second

pitch = min(max(round(notes(:, 1)), 0), 127);
vel   = min(max(round(notes(:, 2)), 1), 127);
chan  = mod(round(notes(:, 5)), 16);
onT   = round(notes(:, 3) * ticksPerSec);
offT  = max(round(notes(:, 4) * ticksPerSec), onT + 1);
n     = numel(pitch);

% one row per event: [tick, isNoteOn, statusByte, data1, data2]
% sorting on (tick, isNoteOn) puts note-offs before note-ons at the same tick
ev = [offT, zeros(n, 1), 128 + chan, pitch, repmat(64, n, 1);
      onT,  ones(n, 1),  144 + chan, pitch, vel];
ev = sortrows(ev, [1 2]);

chans = unique(chan)';
data  = zeros(1, 7 + 3 * numel(chans) + 7 * size(ev, 1) + 4);
k = 0;
% tempo
data(k+1:k+7) = [0, 255, 81, 3, floor(usPerQuarter / 65536), ...
                 mod(floor(usPerQuarter / 256), 256), mod(usPerQuarter, 256)];
k = k + 7;
% instrument on every channel used
for c = chans
    data(k+1:k+3) = [0, 192 + c, program];
    k = k + 3;
end
% notes
prevTick = 0;
for i = 1:size(ev, 1)
    msg = [varLenBytes(ev(i, 1) - prevTick), ev(i, 3:5)];
    data(k+1:k+numel(msg)) = msg;
    k = k + numel(msg);
    prevTick = ev(i, 1);
end
% end of track
data(k+1:k+4) = [0, 255, 47, 0];
k = k + 4;
data = data(1:k);

header      = [77 84 104 100, 0 0 0 6, 0 0, 0 1, floor(tpq / 256), mod(tpq, 256)];
trackHeader = [77 84 114 107, mod(floor(k ./ [16777216 65536 256 1]), 256)];

fid = fopen(filename, 'w');
if fid < 0
    error('writeNotesMidi:open', 'Cannot write file: %s', filename);
end
fwrite(fid, [header, trackHeader, data], 'uint8');
fclose(fid);
end

% =========================================================================
function bytes = varLenBytes(v)
bytes = mod(v, 128);
v = floor(v / 128);
while v > 0
    bytes = [mod(v, 128) + 128, bytes]; %#ok<AGROW>
    v = floor(v / 128);
end
end
