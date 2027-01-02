# nets/ — the evaluation network

This directory holds the NNUE network the engine plays with. The repo always
ships exactly **one** net — the current one. Older networks are available from
older [releases](https://github.com/LinkLikesLattes/SimpleChess/releases); each
release's source archive contains the net that version shipped with.

## Naming: `SCNNUEv<MAJOR>-<YYYY-MM-DD>.scnnue`

Example: `SCNNUEv4-2026-12-28.scnnue` — the network for the 4.x engine line,
exported/quantized on 28 Dec 2026.

- **`<MAJOR>`** is the engine's major version and encodes **format
  compatibility**: a major bump means the network architecture or file format
  changed and older/newer nets are not interchangeable across it.
- **`<YYYY-MM-DD>`** is the export date, year-month-day **specifically so
  filenames sort chronologically**. Retraining the network does *not* bump the
  engine version — within a major, nets are distinguished by date alone.

## Discovery

At startup the engine scans `nets/` (and the directory beside the binary) and
loads, in order of preference:

1. the **newest net of its own major** (by date),
2. else it **exits with an error**. There is no fallback evaluation; the engine
   does not run without a network.

A net of a *higher* major is never loaded — it may be format-incompatible with
this build. To use a specific file regardless of discovery, set the UCI option
`EvalFile` to its path.

## Format

`.scnnue` (file magic `SCNQ`) is the pre-quantized int8 playing format: an int8
feature transformer and first layer, float output layers, quantized once from the
trainer's float export. The float form (`.scnnuefl`, magic `SCNF`) is a training
artifact and is not shipped in the repo. Networks of the 3.x engines (`.scn5`) do
not load in SimpleChess 4, and 3.x engines do not load these.

The network is trained on self-play and games against other engines, all labelled
by SimpleChess itself; the trainer and training data live outside this repository.
