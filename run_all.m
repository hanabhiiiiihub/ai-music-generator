%% RUN_ALL - the whole pipeline: preprocess -> train -> generate
%
% First time: set cfg.quickTest = true in music_config.m and run this script
% (about 5-10 minutes on 200 files) to make sure everything works on your PC.
% Then set cfg.quickTest = false and run it again for the full ~11,000 files.
%
% Step 1 is skipped automatically once data\tokens.mat exists, and step 2
% resumes from its last checkpoint, so it is safe to re-run this script.

step1_preprocess
step2_train
step3_generate
