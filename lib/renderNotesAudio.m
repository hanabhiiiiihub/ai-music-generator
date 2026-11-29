function y = renderNotesAudio(notes, fs)
%RENDERNOTESAUDIO  Very simple piano-like synth, so you can listen without a MIDI player.
%
%   y = renderNotesAudio(notes, fs)      notes: [pitch velocity startSec endSec channel]
%   Use with audiowrite(file, y, fs) or sound(y, fs).

if nargin < 2
    fs = 22050;
end
if isempty(notes)
    y = zeros(fs, 1);
    return
end
release = 0.25;                                          % seconds of fade after key-up
y = zeros(ceil((max(notes(:, 4)) + release + 0.5) * fs), 1);
for i = 1:size(notes, 1)
    f    = 440 * 2 ^ ((notes(i, 1) - 69) / 12);
    held = notes(i, 4) - notes(i, 3);
    t    = (0:round((held + release) * fs) - 1)' / fs;
    env  = exp(-2.5 * t) .* min(1, t / 0.005);            % fast attack, piano-like decay
    after = t > held;
    env(after) = env(after) .* exp(-(t(after) - held) / 0.06);
    tone = sin(2*pi*f*t) ...
         + 0.4  * (2*f < fs/2) * sin(4*pi*f*t) ...
         + 0.15 * (3*f < fs/2) * sin(6*pi*f*t);           % harmonics below Nyquist only
    s = round(notes(i, 3) * fs) + 1;
    e = min(s + numel(t) - 1, numel(y));
    y(s:e) = y(s:e) + (notes(i, 2) / 127) * env(1:e-s+1) .* tone(1:e-s+1);
end
y = 0.9 * y / (max(abs(y)) + eps);
end
