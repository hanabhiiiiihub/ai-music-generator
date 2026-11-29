function [X, T] = windowsToOneHot(tokens, starts, seqLen, vocabSize)
%WINDOWSTOONEHOT  Cut training windows out of the token stream and one-hot encode them.
%
%   [X, T] = windowsToOneHot(tokens, starts, seqLen, vocabSize)
%   X : vocabSize x numWindows x seqLen   the input tokens          ('CBT' layout)
%   T : vocabSize x numWindows x seqLen   the token that comes next  (the target)

starts = double(starts(:));
idx = starts + (0:seqLen);                       % numWindows x (seqLen + 1)
w   = reshape(double(tokens(idx)), size(idx));
X = oneHotTokens(w(:, 1:end-1), vocabSize);
T = oneHotTokens(w(:, 2:end),   vocabSize);
end
