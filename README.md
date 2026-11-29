# AI Music Generator: an LSTM that learns from MIDI files and writes new music (MATLAB)

Train a 2-layer LSTM on a folder of MIDI files (developed on ~11,000 MIDI files on a
16 GB laptop) and generate new pieces as `.mid`, `.wav` and piano-roll images. You only edit one
file (`music_config.m`) and run three steps.

**Result on ~11,000 files (CPU, 12,000 iterations):** validation loss **3.06** per token, against
**4.89** for a model that only knows how common each note is. In other words, the network learned
real musical patterns instead of repeating the most common note.

```
ai-music-generator\
  music_config.m      <- all settings (MIDI folder path, model size, ...)
  run_all.m           <- runs the 3 steps below in order
  step1_preprocess.m  read every MIDI file once        -> data\tokens.mat
  step2_train.m       train the LSTM (resumable)       -> checkpoints\music_lstm_best.mat
  step3_generate.m    write new pieces                 -> generated\*.mid  *.wav  *.png
  lib\                helper functions (MIDI reader/writer, tokens, sampling, plots)
```

## Quick start

1. Clone or download this repository.
2. Open `music_config.m` and set `cfg.midiFolder` to the folder holding your MIDI files
   (subfolders are searched too). The dataset is not included in this repository.
3. **Test first.** Set `cfg.quickTest = true` and run `run_all`. This uses 200 files and a short
   training run (about 5-10 minutes). It should end with three `.mid` / `.wav` files in
   `generated_quicktest\`. They will sound rough, because the model has barely trained.
4. **Full run.** Set `cfg.quickTest = false` and run `run_all` again.

You can stop training at any time with **Ctrl+C**. Running `step2_train` (or `run_all`) again picks
up from the last checkpoint. `step3_generate` works as soon as one checkpoint exists.

**Requirements:** MATLAB R2021a or newer and the Deep Learning Toolbox.
The Parallel Computing Toolbox is optional: it gives faster preprocessing, and it lets you train
on an NVIDIA GPU. Statistics, Audio and Text Analytics toolboxes are not needed.
No third-party MIDI toolbox is needed: the MIDI reader and writer are in `lib\`.

## Why the first version didn't work

An earlier attempt (not in this repository) used Ken Schutte's MIDI toolbox and `trainNetwork`
and only ever produced note 62 over and over. These were the causes, and each one is fixed here:

| Where | Problem | Effect |
|---|---|---|
| `loadmid.m` → `Generated_Melody.csv` | The note number was fed in as one plain number (`sequenceInputLayer(1)`), so to the network note 61 is "almost" 62 | It can't tell notes apart and only learns which note is most common |
| same | `classify()` always takes the single most likely note | Once it picked 62 it picked 62 forever (rows 51-150 of the CSV) |
| same | `simpleMidiParse` scans raw bytes for 0x90-0x9F | It misses every note stored with *running status* (most files), reads timing bytes as notes, and mixes in drums |
| same | Learning rate 0.01 and no gradient clipping | Unstable LSTM training |
| `checkmidi.m` | `readmidi` returns a **struct**, so `nmat(:,3)` errors, and the `try/catch` hides the error | "No notes were extracted" |
| `quicktest.m` | `piano_roll(notes, 0.1)`: the 2nd argument is the *velocity flag*, not the time step. The roll is also cut down to the pitches used, so it isn't 128 rows. `piano_roll2notes` doesn't exist. `writemidi` was given a matrix (it needs `matrix2midi` first) | Errors. A regression net on an almost-empty piano roll would learn to output silence anyway |
| `musicgenerateload.m` | Needs `music_data_preprocessed.mat`, which no script creates. `allNotes` is undefined. `FinalValidationAccuracy` is NaN without validation data. `mkdir(outputDir')` transposes the folder name. `randsample` needs the Statistics Toolbox. `writemidi` was given a matrix | Errors |
| DiffusionMusic `readmidi.m` | Leftover debug `disp(...)` lines. `readmidi` + `midiInfo` are far too slow for 11,000 files | Console spam, hours of parsing |
| Memory | 11,000 files cut into overlapping windows and stored as a cell array = tens of millions of cells | Out of memory on 16 GB |

## How the new version works

**1. Reading (step 1).** `lib\readMidiNotes.m` is a new MIDI reader. It handles running status,
tempo changes, note-on with velocity 0, format 0/1/2 files and SMPTE timing. It skips drums and
corrupt files and prints nothing. Each piece becomes a list of **tokens** (454 in total):

* **Note tokens (440):** "play pitch P (88 piano keys) with length D (5 classes, 0.12 s ... 2 s)"
* **Wait tokens (14):** "move time forward by 50 ms ... 2 s"

  Notes that start together (a chord) come one after another with no wait between them,
  lowest pitch first. This keeps the rhythm and the chords, not just the melody line.

All pieces are stored as a single `int16` token stream, which is only tens of MB even for 11,000 files.

**2. Training (step 2).** The network is one-hot tokens → embedding → LSTM → LSTM → softmax. It
learns to predict the next token at *every* position of each window, not just the last one.
Every mini-batch is a fresh set of random windows cut from the stream, so the full dataset fits
in memory and no huge cell array is ever built. Gradients are clipped, and 2% of the pieces are
held out to measure real progress. A checkpoint is saved every 1000 iterations, and the best
model is saved separately.

The training plot shows a dashed **"note-frequency baseline"**. A model stuck at that level only
knows which notes are common, which is what the old network did. A working model goes clearly
below it.

**3. Generation (step 3).** The model starts from a real excerpt of a held-out piece, or from your
own MIDI file (`cfg.seedMidi`). It then **samples** each next token using a temperature and
top-k, instead of always taking the top choice. For each piece you get a `.mid` (Windows Media
Player, VLC, MuseScore), a `.wav` (a simple built-in synth, so it plays anywhere) and a
piano-roll `.png`. The console also prints quick statistics. A collapsed model would show
1-2 distinct pitches and a huge "longest same-note repeat".

## How long it takes (rough)

| Step | CPU laptop | With NVIDIA GPU |
|---|---|---|
| 1. preprocess 11,000 files | 10-40 min (faster with a parallel pool) | same |
| 2. train 15,000 iterations | about 1-3 h (the script prints the real ETA) | well under 1 h, with a bigger model |
| 3. generate 3 pieces | about 1 min | about 1 min |

## Settings worth changing (`music_config.m`)

* **Better music:** raise `numIterations` (to 30000+) and/or `hiddenUnits` (to 384 or 512) if you have
  the time. On a GPU the bigger model is chosen automatically.
* **Style of output:** `temperatures` (0.8 = safer, 1.2 = wilder) and `topK`.
* **Continue your own tune:** set `seedMidi = 'C:\path\to\tune.mid'`.
* **Out of memory or too slow:** lower `miniBatchSize` (32) or `seqLength` (48).
* **Changed `pitchRange`, `stepSec`, `shiftSteps` or `dur*`?** Set `forceReprocess = true` and delete
  the `checkpoints` folder, because the vocabulary has changed.
