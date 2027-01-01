# Music Generation from Raw Audio

[**Read the project report (PDF)**](output/pdf/music-generation.pdf) · [Experiment results](report/metrics.json)

Does access to more waveform history help WaveNet predict the next audio sample? This PyTorch project compares a gated WaveNet with a variant that adds causal self-attention. Both models generate audio one sample at a time, without MIDI or sheet music.

## Results

The attention layer extended the maximum context from 4 ms to 16 ms. It improved test loss in one of three paired runs. The baseline achieved a slightly lower average loss and trained faster.

| Model | Parameters | Test loss in bits/sample ↓ |
| --- | ---: | ---: |
| WaveNet | 54,272 | **4.9718 ± 0.0391** |
| WaveNet with causal attention | 58,368 | 4.9859 ± 0.0448 |
| Trained attention model with the branch disabled at inference | 58,368 | 5.2117 ± 0.0516 |

Values show the mean and sample standard deviation across seeds 7, 13, and 23. Disabling attention after training raised the loss, indicating that the model relied on the branch. The two test tracks come from one artist, and next-sample loss alone cannot establish musical coherence.

The [musical coherence results](report/coherence.csv) compare six generated clips with six excerpts from the held-out tracks. Neither model consistently sustained a pulse or produced ordered pitch changes over 15 seconds.

## Quick start

Install the dependencies and run the tests from the repository root. The tests use synthetic inputs and require no recordings.

```sh
python -m pip install -r requirements.txt
make test
```

## Reproduce the experiment

The [recording manifest and run history](report/metrics.json) describe the nine MP3s, artist splits, training settings, and per-track scores. Supply local copies of the recordings in one folder. The repository excludes audio files, processed data, and model checkpoints.

```sh
make reproduce SOURCE="/path/to/mp3songs"
```

The workflow runs the tests, prepares the data, trains both models, verifies the checkpoints, generates two one-second diagnostics and six 15-second clips, evaluates musical coherence, and regenerates the plots and CSV tables. It overwrites matching local outputs. The archived metrics in `report/metrics.json` stay unchanged. The published PDF describes the archived run.

| Step | Implementation | Output |
| --- | --- | --- |
| `make prepare SOURCE="/path/to/mp3songs"` | [Audio preprocessing](prepare.py) | 16 kHz mono tracks with 256-level μ-law encoding in `data/` |
| `make train` | [Models](model.py) and [paired training](train.py) | Checkpoints and `runs/metrics.json` |
| `make verify` | [Evaluation checks](verify.py) | Recomputed test and ablation scores checked against the run log |
| `make samples` | [Autoregressive sampling](generate.py) | `runs/baseline.wav` and `runs/attention.wav` |
| `make long-samples` | [Paired sampling](long_samples.py) | Three 15-second clips per model in `runs/long/` |
| `make evaluate` | [Acoustic and musical metrics](evaluate.py) | Clip-level metrics, coherence table and figure |
| `make figures` | [Plots and tables](figures.py) | Validation curves, test scores, and audio diagnostics in `report/` |

For a different collection, edit the artist prefixes in `SPLITS` in [prepare.py](prepare.py) and assign each artist to one split. Every split needs at least one recording.

## Generate a sample

After training, use a local checkpoint to sample from a synthetic noise prompt. The output excludes the prompt.

```sh
python generate.py runs/attention_7.pt --seconds 1 --seed 42 --temperature 1 --out runs/example.wav
```

One second of audio requires 16,000 sequential predictions. The reported experiments used Python 3.9.13, PyTorch 1.9.1 on CPU, NumPy 1.21.5, SciPy 1.9.1, SoundFile 0.13.1, and Matplotlib 3.5.2. Scores and generated samples may vary across platforms.

## Evaluate longer clips

Run `make long-samples` after training, followed by `make evaluate`. On macOS the sampler uses clang++ and Accelerate, with logits checked against PyTorch. On other systems it uses PyTorch. To use that path on macOS, run `PYTHONPATH=.deps python long_samples.py --portable`. Floating-point differences may produce different sampled trajectories.

The [evaluation](evaluate.py) compares the generated clips with six equally long excerpts from the test split. It writes spectral centroid, spectral flatness, zero-crossing rate, RMS, pitch-class profiles, periodic-frame counts, onset autocorrelation and chroma statistics to `runs/long/metrics.json`. The reference excerpts stay in a local cache for distance calculations. A zero count of periodic frames means the pitch detector could not estimate a pitch distribution at the chosen threshold.

### Optional Fréchet Audio Distance

The [distance calculation](fad.py) uses the [AudioSet VGGish checkpoint](https://github.com/tensorflow/models/tree/master/research/audioset/vggish) and one-second windows following the [FAD implementation](https://github.com/google-research/google-research/tree/master/frechet_audio_distance). It checks the checkpoint digest and the embedding statistics of a 1 kHz tone. Use a separate Python 3.12 environment with TensorFlow 2.16.2.

```sh
mkdir -p tmp
python3.12 -m venv tmp/fad-env
tmp/fad-env/bin/python -m pip install tensorflow==2.16.2
curl -fL https://storage.googleapis.com/audioset/vggish_model.ckpt -o tmp/vggish_model.ckpt
make fad FAD_PYTHON=tmp/fad-env/bin/python
```

Run this after `make evaluate`. Results are saved in `runs/long/fad.json`. With only 45 generated windows per model and 90 reference windows, the covariance estimates are rank deficient. Treat the distances as exploratory.

## Report format

The report adapts the [CNMAC v2.0 template](https://www.overleaf.com/latex/templates/modelo-para-submissao-de-resumos-para-o-cnmac-v2-dot-0/qtqxfdmgttng) by SBMAC, Luiz-Rafael Santos and Pedro Henrique de Almeida Konzen, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The English full-paper layout uses a University of Luxembourg course header.
