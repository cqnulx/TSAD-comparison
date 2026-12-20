# Methods and references

Each detector uses the [shared scoring protocol](README.md#local-scoring-protocol). The tables describe how this package implements and scores each method. Select a detector name to read the source.

## Time and frequency

| Detector | Local implementation | Reference |
| --- | --- | --- |
| [SpectralMixer](tsad_benchmark/baselines/spectralmixer/model.py) | Overlapping five-bin spectral patches (stride three), continuous channel gates, alternating updates, endpoint MSE plus 0.2 times the window spectral error. | X. Wu et al., ICLR 2025 |
| [DualTF](tsad_benchmark/baselines/dualtf/model.py) | Two single-layer association models on time samples and overlapping eight-sample FFT magnitudes; average of endpoint energies. | Nam et al., The Web Conference 2024, pp. 4204–4215 |
| [TFAD](tsad_benchmark/baselines/tfad/model.py) | Time and FFT convolution branches compare the entire window to its 24-step prefix. Synthetic spikes provide negative pairs. | Zhang et al., CIKM 2022, pp. 2497–2507 |

## Transformers and attention

| Detector | Local implementation | Reference |
| --- | --- | --- |
| [iTransformer](tsad_benchmark/baselines/itransformer/model.py) | One inverted encoder block with one token per variable; the output projects each token back to a window. | [Liu et al., ICLR 2024](https://arxiv.org/abs/2310.06625) |
| [AnomalyTransformer](tsad_benchmark/baselines/anomalytransformer/model.py) | Single-head attention, a learned Gaussian scale per time step and opposite stopped gradients for the two association losses. | [Xu et al., ICLR 2022](https://arxiv.org/abs/2110.02642) |
| [DCdetector](tsad_benchmark/baselines/dcdetector/model.py) | Two patch sizes (4 and 8), channel-wise patch and offset attention, and softmax over negative symmetric KL divergences. | Yang et al., KDD 2023 |
| [PatchTST](tsad_benchmark/baselines/patchtst/model.py) | Eight-sample patches at stride four, shared across sensors, with one attention block and a linear head. | [Nie et al., ICLR 2023](https://arxiv.org/abs/2211.14730) |
| [TranAD](tsad_benchmark/baselines/tranad/model.py) | Shared transformer encoder, two decoder passes and a first-pass error focus. The second reconstruction scores the endpoint. | [imperial-qore/TranAD](https://github.com/imperial-qore/TranAD/blob/7ffb98d0c18189cc3d9ab732b4cb0278200a0af0/src/models.py) |

## Temporal convolutions and linear models

| Detector | Local implementation | Reference |
| --- | --- | --- |
| [ModernTCN](tsad_benchmark/baselines/moderntcn/model.py) | One depthwise temporal block with grouped feature and sensor mixing, followed by a linear window head. | Luo and Wang, ICLR 2024 |
| [TimesNet](tsad_benchmark/baselines/timesnet/model.py) | The strongest two non-DC frequencies per sample select period grids for a single convolution block with three kernel sizes. | [H. Wu et al., ICLR 2023](https://arxiv.org/abs/2210.02186) |
| [DLinear](tsad_benchmark/baselines/dlinear/model.py) | Replicate-padded nine-point moving average and separate temporal projections of trend and residual. | [Zeng et al., AAAI 2023](https://arxiv.org/abs/2205.13504) |
| [NLinear](tsad_benchmark/baselines/nlinear/model.py) | Shared temporal projection of deviations from the current endpoint, then restoration of its level. | [Zeng et al., AAAI 2023](https://arxiv.org/abs/2205.13504) |

## Sensor graphs

| Detector | Local implementation | Reference |
| --- | --- | --- |
| [GDN](tsad_benchmark/baselines/gdn/model.py) | Cosine graph with up to five neighbors including self; maximum forecast error after training median and IQR scaling. | [d-ailin/GDN](https://github.com/d-ailin/GDN/blob/9853899da860682669a134e4af315d036aab4eca/models/GDN.py) |
| [MTAD-GAT](tsad_benchmark/baselines/mtad_gat/model.py) | Additive sensor and temporal attention followed by a GRU. Combine one-step forecast error with the last context reconstruction error. | [ML4ITS/mtad-gat-pytorch](https://github.com/ML4ITS/mtad-gat-pytorch/blob/a3719416527d57e0e364f9b489c5368ade1bc8e7/mtad_gat.py) |

## Latent representations

| Detector | Local implementation | Reference |
| --- | --- | --- |
| [AutoEncoder](tsad_benchmark/baselines/autoencoder/model.py) | Fully connected encoder and decoder with a 12-dimensional latent representation of a flattened window. | Sakurada and Yairi, MLSDA 2014 |
| [USAD](tsad_benchmark/baselines/usad/model.py) | Two optimizer steps alternate the two decoder objectives; combine direct and cyclic reconstruction errors. | [manigalati/usad](https://github.com/manigalati/usad/blob/e25af45c8e1c32783aed94fc7e5ab85effef2b1a/usad.py) |
| [OmniAnomaly](tsad_benchmark/baselines/omnianomaly/model.py) | GRU posterior, one planar flow, a learned linear Gaussian transition and GRU decoder. Score the Gaussian negative log likelihood at the transformed posterior mean. | [NetManAIOps/OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/blob/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/omni_anomaly/model.py) |
| [DeepSVDD](tsad_benchmark/baselines/deepsvdd/model.py) | Bias-free one-class MLP on flattened windows with a fixed center initialized from training embeddings. | [lukasruff/Deep-SVDD-PyTorch](https://github.com/lukasruff/Deep-SVDD-PyTorch/blob/1901612d595e23675fb75c4ebb563dd0ffebc21e/src/optim/deepSVDD_trainer.py) |
| [MSCRED](tsad_benchmark/baselines/mscred/model.py) | Four signature snapshots at scales 4, 8 and 16. One ConvLSTM stage with temporal attention reconstructs the latest matrix. | [wxdang/MSCRED](https://github.com/wxdang/MSCRED/blob/e8646fe61a00f8f8d402c43901441c5745d415ed/cnn_lstm/convlstm.py) |

## Statistics, kernels and isolation trees

| Detector | Local implementation | Reference |
| --- | --- | --- |
| [OCSVM](tsad_benchmark/baselines/ocsvm/model.py) | scikit-learn RBF one-class SVM with negative decision function as the score. | [scikit-learn: OneClassSVM](https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html) |
| [IsolationForest](tsad_benchmark/baselines/isolationforest/model.py) | scikit-learn isolation forest with 100 trees; negative sample score. | [scikit-learn: IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) |
| [PCA](tsad_benchmark/baselines/pca/model.py) | NumPy SVD. Keep 90% of training variance up to one fewer than the available directions. Score the residual energy; one channel uses the training mean as its reference. | [NumPy: SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) |
| [HBOS](tsad_benchmark/baselines/hbos/model.py) | Ten equal-width bins per feature, smoothed training counts and a separate penalty outside the observed range. | Goldstein and Dengel, KI 2012 |
| [ECOD](tsad_benchmark/baselines/ecod/model.py) | Smoothed empirical marginal tails and a skew-aware maximum, fitted once on training rows. | [yzhao062/pyod](https://github.com/yzhao062/pyod/blob/a94681fac14f24991410edb2b6fc21cf68339e27/pyod/models/ecod.py) |
| [COPOD](tsad_benchmark/baselines/copod/model.py) | Smoothed training marginals and a skew-aware combination of joint tail surprisals. | [yzhao062/pyod](https://github.com/yzhao062/pyod/blob/a94681fac14f24991410edb2b6fc21cf68339e27/pyod/models/copod.py) |
| [DIF](tsad_benchmark/baselines/dif/model.py) | Eight fixed random two-layer embeddings, eight isolation trees per embedding, and a path split-distance multiplier. | [yzhao062/pyod](https://github.com/yzhao062/pyod/blob/a94681fac14f24991410edb2b6fc21cf68339e27/pyod/models/dif.py) |

## Comparing scores

Fit each detector on the same training split and evaluate it against the same test labels. Compare AUROC or average precision across detectors, since raw scores have different units. For reproducibility, record the package version, data split and scoring protocol.

Please cite the original methods you use. The [MIT license](LICENSE) covers this repository's implementation. Linked projects and datasets retain their own terms.
