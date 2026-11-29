function s = fmtDuration(sec)
%FMTDURATION  Seconds -> '1h 05m 09s'.
sec = max(0, round(sec));
s = sprintf('%dh %02dm %02ds', floor(sec / 3600), floor(mod(sec, 3600) / 60), mod(sec, 60));
end
