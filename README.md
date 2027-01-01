# Music Generation from Raw Audio

[**Read the project report (PDF)**](output/pdf/music-generation.pdf) · [LaTeX source](report/main.tex) · [Experiment results](report/metrics.json)

Does access to more waveform history help WaveNet predict the next audio sample? This PyTorch project compares a gated WaveNet with a variant that adds causal self-attention. Both models generate audio one sample at a time, without MIDI or sheet music.

## Results

The attention layer extended the maximum context from 4 ms to 16 ms. It improved test loss in one of three paired runs. The baseline achieved a slightly lower average loss and trained faster.

| Model | Parameters | Test loss in bits/sample ↓ |
| --- | ---: | ---: |
| WaveNet | 54,272 | **4.9718 ± 0.0391** |
| WaveNet with causal attention | 58,368 | 4.9859 ± 0.0448 |
| Trained attention model with the branch disabled at inference | 58,368 | 5.2117 ± 0.0516 |

Values show the mean and sample standard deviation across seeds 7, 13, and 23. Disabling attention after training raised the loss, indicating that the model relied on the branch. The two test tracks come from one artist, and next-sample loss alone cannot establish musical coherence.

## Quick start

Install the dependencies and run the tests from the repository root. The tests use synthetic inputs and require no recordings.

```sh
python -m pip install -r requirements.txt
make test
```

Run `make report` to compile the [PDF](output/pdf/music-generation.pdf) from the included figures and tables. This requires Make and a TeX distribution with pdfLaTeX, newpx, Source Sans Pro, and TikZ.

## Reproduce the experiment

The [recording manifest and run history](report/metrics.json) describe the nine MP3s, artist splits, training settings, and per-track scores. Supply local copies of the recordings in one folder. The repository excludes audio files, processed data, and model checkpoints.

```sh
make reproduce SOURCE="/path/to/mp3songs"
```

The workflow runs the tests, prepares the data, trains both models, verifies the checkpoints, generates two one-second samples, and rebuilds the figures and report. It overwrites matching local outputs. The archived metrics in `report/metrics.json` stay unchanged. Review the report text if you change the experiment settings.

| Step | Implementation | Output |
| --- | --- | --- |
| `make prepare SOURCE="/path/to/mp3songs"` | [Audio preprocessing](prepare.py) | 16 kHz mono tracks with 256-level μ-law encoding in `data/` |
| `make train` | [Models](model.py) and [paired training](train.py) | Checkpoints and `runs/metrics.json` |
| `make verify` | [Evaluation checks](verify.py) | Recomputed test and ablation scores checked against the run log |
| `make samples` | [Autoregressive sampling](generate.py) | `runs/baseline.wav` and `runs/attention.wav` |
| `make figures` | [Plots and tables](figures.py) | Validation curves, test scores, and audio diagnostics in `report/` |
| `make report` | [LaTeX report](report/main.tex) | [Project report (PDF)](output/pdf/music-generation.pdf) |

For a different collection, edit the artist prefixes in `SPLITS` in [prepare.py](prepare.py) and assign each artist to one split. Every split needs at least one recording.

## Generate a sample

After training, use a local checkpoint to sample from a synthetic noise prompt. The output excludes the prompt.

```sh
python generate.py runs/attention_7.pt --seconds 1 --seed 42 --temperature 1 --out runs/example.wav
```

One second of audio requires 16,000 sequential predictions. The reported experiments used Python 3.9.13, PyTorch 1.9.1 on CPU, NumPy 1.21.5, SciPy 1.9.1, SoundFile 0.13.1, and Matplotlib 3.5.2. Scores and generated samples may vary across platforms.
