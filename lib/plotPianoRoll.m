function fig = plotPianoRoll(notes, titleText, visible)
%PLOTPIANOROLL  Draw notes [pitch velocity startSec endSec channel] as a piano roll.
%
%   fig = plotPianoRoll(notes, titleText)
%   fig = plotPianoRoll(notes, titleText, 'off')   draw without showing a window

if nargin < 3
    visible = 'on';
end
fig = figure('Color', 'w', 'Position', [100 100 1200 420], 'Visible', visible, 'Name', titleText);
ax = axes(fig);
if ~isempty(notes)
    x = [notes(:, 3), notes(:, 4), notes(:, 4), notes(:, 3)]';
    y = [notes(:, 1) - 0.4, notes(:, 1) - 0.4, notes(:, 1) + 0.4, notes(:, 1) + 0.4]';
    patch(ax, 'XData', x, 'YData', y, 'FaceColor', [0.18 0.45 0.75], 'EdgeColor', 'none');
    ylim(ax, [min(notes(:, 1)) - 3, max(notes(:, 1)) + 3]);
    xlim(ax, [0, max(notes(:, 4)) + 0.5]);
end
grid(ax, 'on');
box(ax, 'on');
xlabel(ax, 'Time (s)');
ylabel(ax, 'MIDI pitch (60 = middle C)');
title(ax, titleText, 'Interpreter', 'none');
end
