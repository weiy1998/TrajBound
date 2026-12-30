# Method and implementation notes

This guide follows the equation numbers in manuscript v56. Each observation window contains five frames. Only RA and RD receive semantic supervision.

## Trainable parameters

| Component | Parameters |
| --- | ---: |
| RA encoder, decoder, embedding, classifier | 375,268 |
| RD encoder, decoder, embedding, classifier | 375,268 |
| AD encoder, decoder, embedding | 375,200 |
| RD to RA gate | 13 |
| RA to RD gate | 13 |
| **Total** | **1,125,762** |

The count is the sum of numel() over trainable parameters. It equals 1.125762 million, which rounds to 1.13 million. Batch normalization running statistics are buffers. No parameters are added to pad this count.

Each branch maps 1 → 32 → 64 → 256 channels through three 3D convolutions, followed by batch normalization and ReLU. Temporal kernels 3, 3 and 1 without temporal padding reduce 5 → 3 → 1 → 1. RA downsamples both image axes. RD and AD preserve Doppler resolution. Each of the three decoder stages upsamples the downsampled axes and applies a 3 × 3 convolution and ReLU, producing 64, 32 and 16 channels. There are separate 16-dimensional normalized projections and two four-class heads.

## Equation map

| Equations | Code | Checks |
| --- | --- | --- |
| 1 | backbone.Branch | Independent RA and RD base distributions |
| 2–8 | geometry.vertices, _table and Trajectory.block | Exact polygon vertices, common motion hypothesis across all valid histories |
| 9–11 | transfer.ad_rank, compatibility and weights | Inclusive column rank, three embeddings and log-weight shift |
| 12–14 | transfer.Transfer and model.TrajBound | Frozen pre-update sources in both directions, separate gates |
| 15–18 | transfer.statistic | Strict threshold on the minimum normalized signed numerator |
| 19–20 | Tests and analysis | Acceptance inclusion and margin decomposition are analytical results |
| 21–24 | transfer.minimum_margin and _ordered_mean | All switch positions with active endpoint gradients |
| 25–26 | loss.objective | CE, soft Dice, base supervision and true-class hinge |
| 27–29 | metrics.Scores and Instances | Global confusion matrices and instance-frame local scores |

## Geometry and registration

The encoder input is normalized independently per frame and view using the median and IQR with a floor of 1e-6. For the historical signal only, normalize again by dividing by four and clipping to [0,1]. RA row i corresponds to radar row r = 256 − i, so RA rows 252 through 1 in descending order align with RD rows 4 through 255. AD row 255 − a corresponds to RA column a. Positive radial velocity increases range. Doppler column 32 is stationary.

The rectangular offset–velocity domain is partitioned by the stationary line and the moving interpolation knots. The implementation checks intersections with the edges, nonparallel line intersections and corners. It explicitly evaluates the nominal center. All azimuths and common range blocks reuse the same column geometry. Corner validity is computed for the full cell, including in the fixed-range comparison. An excluded history contributes zero to a sum divided by four. Safe index clamping is masked out at invalid locations.

A block size of eight common range rows controls temporary tensors. Changing the block size does not change the set of candidate pairs. The partition and timestamp checks use CPU double precision. Signal evaluation is performed on the model device. The Python implementation prioritizes explicit, inspectable computations. Performance depends on the number of vertices and the device.

## Two different decisions

At inference, the nominal fused probabilities determine a leading class. For each competitor the score uses lower weights for nonnegative excess margin terms and upper weights for negative terms. A query receives the nominal probabilities only when the smallest score strictly exceeds the specified numerical tolerance. Rejected queries keep their target-view base probabilities.

During training, all valid labels supervise the nominal and base distributions. The minimum margin uses only valid labeled cells inside the common grid. The source probability differences are sorted once per class pair and range row. Prefix and suffix sums enumerate all possible switches between upper and lower weights. The minimizing switch is selected without gradient tracking. Its weighted mean is recomputed from the original source probabilities and the active endpoints, preserving gradients. Ties choose an active branch. In the manuscript example, the training margin is −1/6 and the inference score is −0.025.

## Explicit implementation choices

Some details cannot be recovered uniquely from a paper. The defaults here use same spatial padding, no encoder convolution bias before batch normalization, decoder and projection biases, bilinear interpolation with align_corners=False, PyTorch initializers, linear quantiles and no additional skip connections. The map source defaults to processed. The seed 42 is an implementation default. It is not a claim about the original runs.

Soft Dice uses the sum of probabilities plus the sum of one-hot labels as the denominator, with 1e-7 added to numerator and denominator. In the confusion matrix report, an absent class with zero union receives zero. Every class is included in the mean. Change and acceptance percentages use all valid view pixels, including unchanged pixels outside the common domain. The selection rule and metrics are computed before rounding. The original setting for any ambiguous convention should be checked against the experimental code if available.

## Python API

Use an exported window with a matching checkpoint. The checkpoint contains the grid and protocol configuration.

~~~python
from pathlib import Path

import torch

from trajbound.diagnostics import read_window
from trajbound.engine import load_model

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = load_model(Path("runs/carrada/best.pt"), device)
maps, seconds = read_window(Path("runs/window.npz"), model.cfg, device)

with torch.inference_mode():
    output = model(maps, seconds)
    ra_class = output["ra"]["prob"].argmax(dim=1)
    rd_class = output["rd"]["prob"].argmax(dim=1)
~~~
