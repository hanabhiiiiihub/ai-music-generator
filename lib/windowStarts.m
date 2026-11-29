function starts = windowStarts(fileStart, fileLen, seqLen, useFile)
%WINDOWSTARTS  Every position where a window of seqLen+1 tokens fits inside one piece.
%
%   starts = windowStarts(fileStart, fileLen, seqLen, useFile)
%   useFile is a logical vector choosing which pieces to use (train or validation).
%   Windows never cross from one piece into the next.

starts = cell(numel(fileStart), 1);
for f = find(useFile(:))'
    nValid = fileLen(f) - seqLen;
    if nValid > 0
        starts{f} = uint32(fileStart(f) + (0:nValid - 1)');
    end
end
starts = vertcat(starts{:});
if isempty(starts)
    starts = zeros(0, 1, 'uint32');
end
end
