# TrajBound

**Trajectory Response Bounds for Multiview Radar Semantic Segmentation Under Range–Doppler Quantization**

[中文使用指南](docs/README_zh.md) · [Data layout](docs/DATA.md) · [Equations and implementation](docs/METHOD.md) · [Verification](docs/VERIFICATION.md)

TrajBound segments the current range–azimuth (RA) and range–Doppler (RD) maps into background, pedestrian, cyclist and car. The model takes five consecutive RA, RD and angle–Doppler (AD) observations. A physical association module bounds motion evidence over each quantization cell. A separate decision in each direction accepts a fused prediction only if its leading class stays ahead of every competitor across the admissible weights.

This PyTorch implementation includes data loading, training, evaluation, prediction, interval diagnostics, benchmarks and numerical tests. Training requires local radar recordings and labels. Prediction and benchmarking require a checkpoint and a five-frame input window. The repository excludes recordings and trained weights.

## Run in a fresh environment

Python 3.10+ is required. In a virtual environment, install a PyTorch build appropriate for your device using the [official installer](https://pytorch.org/get-started/locally/). Run the following from the repository root.

~~~bash
python -m pip install -e .
python -m trajbound params
python -m unittest discover -s tests -v
~~~

The full model has **1,125,762 trainable parameters (1.13 M)**. The tests check the parameter count, trajectory bounds, transfer equations, loss functions and data interfaces.

## Train on CARRADA or CARRADA-RAC

Point the loader at the directory containing the sequence folders. See [the data contract](docs/DATA.md) for masks, time units and split selection. The commands below use Bash and one CUDA device. Replace the path with your dataset root.

~~~bash
DATA=/path/to/Carrada
python -m trajbound check-data --data "$DATA" --config configs/carrada.json
python -m trajbound train --data "$DATA" --config configs/carrada.json \
  --device cuda:0 --workers 0 --run runs/carrada
python -m trajbound evaluate --data "$DATA" --checkpoint runs/carrada/best.pt \
  --device cuda:0 --split test --report runs/carrada/test.json
~~~

Train the calibrated-label protocol independently.

~~~bash
python -m trajbound check-data --data "$DATA" --config configs/carrada-rac.json
python -m trajbound train --data "$DATA" --config configs/carrada-rac.json \
  --device cuda:0 --workers 0 --run runs/rac
python -m trajbound evaluate --data "$DATA" --checkpoint runs/rac/best.pt \
  --device cuda:0 --report runs/rac/test.json
~~~

The defaults use FP32, Adam, 300 epochs, initial learning rate 0.0001 and a factor of 0.9 every 20 epochs. Each forward pass processes one five-frame window. The gradient is averaged over six windows per update and over the actual size of the final incomplete group. The best checkpoint maximizes the mean validation mIoU across RA and RD. The test set is evaluated separately.

Each run writes the resolved config, a JSONL history, the best model and a last-epoch checkpoint with optimizer and scheduler state. Resume at an epoch boundary with the original data.

~~~bash
python -m trajbound train --data "$DATA" --run runs/carrada --resume --device cuda:0
~~~

## Inference and diagnostics

~~~bash
python -m trajbound export --data "$DATA" --split test --index 0 --output runs/window.npz
python -m trajbound predict --checkpoint runs/carrada/best.pt \
  --input runs/window.npz --output runs/pred.npz
python -m trajbound bounds --input runs/window.npz --cell 55 139 23 --output runs/intervals.npz
python -m trajbound benchmark --input runs/window.npz --checkpoint runs/carrada/best.pt \
  --device cuda:0 --warmup 20 --repeats 100
~~~

Use the corresponding config for export and bounds when the protocol or grid differs. A checkpoint stores its own model and protocol configuration. The benchmark uses the same exported five-frame window as prediction. It loads the window and checkpoint before timing. It measures repeated FP32 forward passes with batch size one, including input normalization. On CUDA it synchronizes each iteration and reports peak memory allocated by PyTorch. Disk I/O is excluded.

## Ablations

| Experiment | Option |
| --- | --- |
| Retrain a component configuration | train with --variant local, similarity, ad_rank, ad_embedding, tri_view, motion_only, center or full |
| Remove the training margin penalty | train with --no-margin |
| Fixed-checkpoint selection | evaluate with --rule local, direct, nominal or shared |
| Fixed-checkpoint trajectory changes | evaluate with --variant fixed_range, independent, static, reversed, center or full |
| Local IoU and grouped evaluation | evaluate with --instances /path/to/annotations_frame_oriented.json |
| Save native-view outputs per sequence | evaluate with --dump runs/maps |

Train each ablation in its own run directory. A fixed-checkpoint override changes the inference rule without retraining. Use the full model for these comparisons. The exact sampling rule for the paper's rate-matched baseline was unspecified and is left out. The bounds command exports interval tensors and averages over all common-grid candidates. Those means do not implement the paper's instance-frame-weighted table.

## Reading the source

| File | Responsibility |
| --- | --- |
| trajbound/backbone.py | Three independent encoders, decoders and normalization |
| trajbound/geometry.py | Partition vertices, interpolation, validity and response bounds |
| trajbound/transfer.py | Compatibility, bidirectional gates, stability and exact training margins |
| trajbound/model.py | Registration, range blocks, two simultaneous directions |
| trajbound/loss.py | Joint segmentation and margin objective |
| trajbound/data.py | Sequence splits, native files, masks and timestamps |
| trajbound/metrics.py | Global and local semantic scores |
| trajbound/engine.py | Gradient accumulation, checkpoint selection and evaluation |
| trajbound/diagnostics.py | Window export and response interval inspection |
| tests/ | Geometry, numerical oracles, gradient and data interface checks |

Please cite the original [CARRADA](https://github.com/valeoai/carrada_dataset) and [CARRADA-RAC](https://github.com/zlw9161/CARRADA-RAC) work when using those datasets. Their data and associated terms remain with their providers.
