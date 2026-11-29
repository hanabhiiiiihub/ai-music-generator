function Y = oneHotTokens(w, vocabSize)
%ONEHOTTOKENS  One-hot encode a matrix of token ids.
%
%   Y = oneHotTokens(w, vocabSize)
%   w : numSequences x seqLen token ids (1..vocabSize)
%   Y : vocabSize x numSequences x seqLen single array ('CBT' layout)

[B, L] = size(w);
Y = zeros(vocabSize, B, L, 'single');
[b, l] = ndgrid(1:B, 1:L);
Y(sub2ind([vocabSize, B, L], w(:), b(:), l(:))) = 1;
end
