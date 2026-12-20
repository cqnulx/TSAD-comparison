# TSAD-comparison

Compare **26 time-series anomaly detectors** in Python. Fit them on the same sensor readings, export one score per detector and time step, and evaluate the scores against optional test labels.

## Quick start

Python 3.10+ with NumPy, scikit-learn and PyTorch. Install directly from GitHub:

```bash
python -m pip install "https://github.com/cquqx/TSAD-comparison/archive/refs/heads/main.zip"
python -m tsad_benchmark
```

The default run trains all detectors on a reproducible synthetic series and writes `scores.csv` with 128 test rows and 26 columns. The demo contains a spike, a level shift and a change in the relationship between sensors. The console reports pointwise AUROC and average precision (AP).

## Detectors

Select a detector to open its Python implementation. See [method details and references](SOURCES.md) for the scoring rules.

| Method family | CLI group | Detectors |
| --- | --- | --- |
| Time and frequency | `spectral` | [SpectralMixer](tsad_benchmark/baselines/spectralmixer/model.py), [DualTF](tsad_benchmark/baselines/dualtf/model.py), [TFAD](tsad_benchmark/baselines/tfad/model.py) |
| Transformers and attention | `attention` | [iTransformer](tsad_benchmark/baselines/itransformer/model.py), [AnomalyTransformer](tsad_benchmark/baselines/anomalytransformer/model.py), [DCdetector](tsad_benchmark/baselines/dcdetector/model.py), [PatchTST](tsad_benchmark/baselines/patchtst/model.py), [TranAD](tsad_benchmark/baselines/tranad/model.py) |
| Temporal convolutions and linear models | `temporal` | [ModernTCN](tsad_benchmark/baselines/moderntcn/model.py), [TimesNet](tsad_benchmark/baselines/timesnet/model.py), [DLinear](tsad_benchmark/baselines/dlinear/model.py), [NLinear](tsad_benchmark/baselines/nlinear/model.py) |
| Sensor graphs | `graph` | [GDN](tsad_benchmark/baselines/gdn/model.py), [MTAD-GAT](tsad_benchmark/baselines/mtad_gat/model.py) |
| Latent representations | `latent` | [AutoEncoder](tsad_benchmark/baselines/autoencoder/model.py), [USAD](tsad_benchmark/baselines/usad/model.py), [OmniAnomaly](tsad_benchmark/baselines/omnianomaly/model.py), [DeepSVDD](tsad_benchmark/baselines/deepsvdd/model.py), [MSCRED](tsad_benchmark/baselines/mscred/model.py) |
| Statistics, kernels and isolation trees | `classical` | [OCSVM](tsad_benchmark/baselines/ocsvm/model.py), [IsolationForest](tsad_benchmark/baselines/isolationforest/model.py), [PCA](tsad_benchmark/baselines/pca/model.py), [HBOS](tsad_benchmark/baselines/hbos/model.py), [ECOD](tsad_benchmark/baselines/ecod/model.py), [COPOD](tsad_benchmark/baselines/copod/model.py), [DIF](tsad_benchmark/baselines/dif/model.py) |

```bash
tsad-compare --list
tsad-compare --method PCA TranAD USAD --output example.csv
tsad-compare --group spectral --output spectral.csv
tsad-compare --group graph --output graph.csv
```

Use `python -m tsad_benchmark` in place of `tsad-compare` if you prefer to run the module directly.

## Your own data

```bash
tsad-compare --train train.csv --test test.csv --labels labels.csv --method TimesNet GDN ECOD --output results/scores.csv
```

- Use finite numeric CSV files without headers or NumPy `.npy` arrays. Each row is a time step. The two splits must have the same sensors in the same order, with at least 32 training rows. Exclude timestamps, IDs and labels from sensor columns.
- Omit `--labels` to produce scores only. For evaluation, supply one binary label per test row (0 normal, 1 anomalous), with both classes present. Labels are only used to compute AUROC and AP, without point adjustment.
- The CSV header contains detector names. Each column is aligned to the original test rows. Higher scores indicate more anomalous observations within a detector.

### Python

```python
from tsad_benchmark import detect, get_detector
from tsad_benchmark.data import demo

train, test, labels = demo()
scores = detect(train, test, method="PCA")
model = get_detector("TranAD").fit(train)
tranad_scores = model.score(test)
print(scores.shape, tranad_scores.shape)  # (128,) (128,)
```

### Local scoring protocol

All methods standardize each channel using training statistics. Classical detectors score individual rows. Neural models train for five epochs on up to 4,096 evenly spaced, 32-step windows using seed 42. At test time, each window ends at the row being scored and uses the training tail for initial context. Each `score(test)` call starts from that same tail; pass a continuous test series in one call. Models use CUDA when available and otherwise run on CPU. Pairwise sensor attention and signature matrices use memory quadratic in the channel count.

## External experiment scripts

The [experiment launcher](tsad_benchmark/official.py) can read a local benchmark's script from `scripts/multivariate_detection/<mode>/<dataset>_script/<method>.sh`. Supply the checkout directory and a detector name or script filename without the extension.

```bash
tsad-official --root ./benchmark --method DLinear --dataset MSL --mode detect_score --dry-run
```

The launcher previews the Python command for `scripts/run_benchmark.py`. Remove `--dry-run` to run it using the active environment and the external checkout's data and configuration. Available scripts depend on that checkout.

## Development

```bash
git clone https://github.com/cquqx/TSAD-comparison.git
cd TSAD-comparison
python -m pip install -e .
python -m unittest discover -s tests -v
```

[MIT License](LICENSE) · [Method references](SOURCES.md)
