function tok = sampleToken(p, temperature, topK)
%SAMPLETOKEN  Draw the next token from the network's probabilities.
%
%   tok = sampleToken(p, temperature, topK)
%
%   Always picking the most likely token (what classify() does) makes an
%   LSTM repeat itself forever - that is why the old Generated_Melody.csv
%   ended with note 62 a hundred times. Sampling instead keeps it varied:
%     temperature < 1  safer, more repetitive      > 1  more adventurous
%     topK             only the K most likely tokens can be chosen (0 = all)
%   Needs no extra toolbox (randsample needs the Statistics Toolbox).

logp = log(double(p(:)) + 1e-12) / max(temperature, 1e-3);
if topK > 0 && topK < numel(logp)
    [~, order] = sort(logp, 'descend');
    logp(order(topK + 1:end)) = -Inf;
end
q = exp(logp - max(logp));
q = q / sum(q);
tok = find(rand <= cumsum(q), 1, 'first');
if isempty(tok)
    [~, tok] = max(q);
end
end
