function notes = readMidiNotes(filename, skipDrums)
%READMIDINOTES  Fast, robust reader for Standard MIDI Files (.mid / .midi).
%
%   notes = readMidiNotes(filename)
%   notes = readMidiNotes(filename, skipDrums)
%
%   Returns one row per note, sorted by start time:
%
%       [pitch  velocity  startSec  endSec  channel]
%
%   pitch is the MIDI note number (60 = middle C), channel is 0-15
%   (9 = General MIDI drums). With skipDrums = true (the default) drum notes
%   are left out, because their "pitch" is a drum sound, not a note.
%
%   Compared with readmidi.m + midiInfo.m from the DiffusionMusic toolbox this
%   reader understands running status, tempo changes, note-on with velocity 0,
%   format 0/1/2 files and SMPTE timing, prints nothing, and is fast enough to
%   go through tens of thousands of files.

if nargin < 2
    skipDrums = true;
end

fid = fopen(filename, 'r');
if fid < 0
    error('readMidiNotes:open', 'Cannot open file: %s', filename);
end
b = fread(fid, inf, 'uint8=>double');
fclose(fid);
nb = numel(b);

% ------------------------------------------------------------------ header
if nb < 14 || ~isequal(b(1:4)', [77 84 104 100])            % 'MThd'
    error('readMidiNotes:header', 'Not a MIDI file: %s', filename);
end
hdrLen   = bigEndian(b, 5, 4);
division = bigEndian(b, 13, 2);
if division >= 32768                                         % SMPTE timing
    fps = 256 - floor(division / 256);
    tpf = mod(division, 256);
    if fps <= 0 || tpf <= 0
        error('readMidiNotes:division', 'Bad SMPTE timing in %s', filename);
    end
    ticksPerQuarter = NaN;
    secPerTick = 1 / (fps * tpf);
else
    ticksPerQuarter = division;
    secPerTick = NaN;
    if ticksPerQuarter == 0
        error('readMidiNotes:division', 'Zero ticks per quarter note in %s', filename);
    end
end

% ----------------------------------------------------- preallocate events
maxEv   = floor(nb / 3) + 16;            % a note event needs at least 3 bytes
evTick  = zeros(maxEv, 1);
evPitch = zeros(maxEv, 1);
evVel   = zeros(maxEv, 1);
evChan  = zeros(maxEv, 1);
evOn    = false(maxEv, 1);
nEv     = 0;

maxTempo  = floor(nb / 6) + 2;           % a tempo event needs at least 7 bytes
tempoTick = zeros(maxTempo, 1);
tempoUs   = zeros(maxTempo, 1);
nTempo    = 0;

% ------------------------------------------------------------ track chunks
pos = 9 + hdrLen;                        % first byte after the header chunk
while pos + 7 <= nb
    chunkLen = bigEndian(b, pos + 4, 4);
    isTrack  = b(pos) == 77 && b(pos+1) == 84 && b(pos+2) == 114 && b(pos+3) == 107;  % 'MTrk'
    p    = pos + 8;
    pEnd = min(pos + 7 + chunkLen, nb);  % last byte of this chunk
    pos  = pos + 8 + chunkLen;
    if ~isTrack
        continue                         % skip unknown chunk types
    end

    tick   = 0;
    status = 0;                          % running status
    while p <= pEnd
        % ---- delta time (variable-length quantity)
        delta = 0;
        c = 128;
        while c >= 128 && p <= pEnd
            c = b(p);
            p = p + 1;
            delta = delta * 128 + mod(c, 128);
        end
        if p > pEnd
            break
        end
        tick = tick + delta;
        c = b(p);

        if c == 255                                      % ---- meta event
            if p + 1 > pEnd
                break
            end
            metaType = b(p + 1);
            [len, p] = readVarLen(b, p + 2, pEnd);
            if metaType == 81 && len == 3 && p + 2 <= pEnd       % set tempo
                nTempo = nTempo + 1;
                tempoTick(nTempo) = tick;
                tempoUs(nTempo)   = b(p) * 65536 + b(p + 1) * 256 + b(p + 2);
            elseif metaType == 47                                % end of track
                break
            end
            p = p + len;

        elseif c == 240 || c == 247                      % ---- sysex
            [len, p] = readVarLen(b, p + 1, pEnd);
            p = p + len;

        else                                             % ---- channel message
            if c >= 128
                status = c;
                p = p + 1;
            elseif status == 0
                break                                    % data byte with no status: corrupt
            end
            hi = floor(status / 16);
            if hi == 12 || hi == 13                      % program change, channel pressure
                p = p + 1;
            elseif hi >= 8 && hi <= 14                   % messages with two data bytes
                if p + 1 > pEnd
                    break
                end
                d1 = b(p);
                d2 = b(p + 1);
                p  = p + 2;
                if (hi == 8 || hi == 9) && d1 < 128      % note off / note on
                    ch = status - 16 * hi;
                    if ~(skipDrums && ch == 9)
                        nEv = nEv + 1;
                        evTick(nEv)  = tick;
                        evPitch(nEv) = d1;
                        evVel(nEv)   = min(d2, 127);
                        evChan(nEv)  = ch;
                        evOn(nEv)    = (hi == 9) && d2 > 0;
                    end
                end
            else                                         % 0xF1-0xFE system messages
                if status == 242
                    p = p + 2;
                elseif status == 241 || status == 243
                    p = p + 1;
                end
                status = 0;
            end
        end
    end
end

if nEv == 0
    notes = zeros(0, 5);
    return
end
evTick  = evTick(1:nEv);
evPitch = evPitch(1:nEv);
evVel   = evVel(1:nEv);
evChan  = evChan(1:nEv);
evOn    = evOn(1:nEv);

% --------------------------------------------------- ticks -> seconds
if isnan(ticksPerQuarter)
    evSec = evTick * secPerTick;
else
    tt = tempoTick(1:nTempo);
    us = tempoUs(1:nTempo);
    [tt, order] = sort(tt);
    us = us(order);
    [tt, last] = unique(tt, 'last');      % several tempo events at one tick: the last one wins
    us = us(last);
    if isempty(tt) || tt(1) > 0
        tt = [0; tt(:)];
        us = [500000; us(:)];             % MIDI default tempo = 120 BPM
    end
    us(us <= 0) = 500000;
    secPerTickSeg = us / (1e6 * ticksPerQuarter);
    segStartSec   = [0; cumsum(diff(tt) .* secPerTickSeg(1:end-1))];
    k     = discretize(evTick, [tt; max(max(evTick), tt(end)) + 1]);   % tempo segment of each event
    evSec = segStartSec(k) + (evTick - tt(k)) .* secPerTickSeg(k);
end

% ------------------------------------------- pair note-ons with note-offs
[~, order] = sortrows([evTick, double(evOn)]);   % at the same tick, note-offs first
openStart = -ones(16, 128);
openVel   = zeros(16, 128);
notes = zeros(sum(evOn), 5);
nN = 0;
for i = order'
    ch = evChan(i) + 1;
    pt = evPitch(i) + 1;
    if openStart(ch, pt) >= 0             % note-off, or the same key struck again
        nN = nN + 1;
        notes(nN, :) = [evPitch(i), openVel(ch, pt), openStart(ch, pt), evSec(i), evChan(i)];
        openStart(ch, pt) = -1;
    end
    if evOn(i)
        openStart(ch, pt) = evSec(i);
        openVel(ch, pt)   = evVel(i);
    end
end

% notes still sounding when the file ends
[chs, pts] = find(openStart >= 0);
endSec = max(evSec);
for j = 1:numel(chs)
    nN = nN + 1;
    notes(nN, :) = [pts(j) - 1, openVel(chs(j), pts(j)), openStart(chs(j), pts(j)), endSec, chs(j) - 1];
end

notes = sortrows(notes(1:nN, :), [3 1]);
end

% =========================================================================
function v = bigEndian(b, p, n)
v = 0;
for k = 0:n-1
    v = v * 256 + b(p + k);
end
end

function [v, p] = readVarLen(b, p, pEnd)
v = 0;
while p <= pEnd
    c = b(p);
    p = p + 1;
    v = v * 128 + mod(c, 128);
    if c < 128
        return
    end
end
end
