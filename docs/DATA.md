# Preparing data

Use a local copy of the [CARRADA](https://github.com/valeoai/carrada_dataset) release with all three map views and dense annotations. For the second protocol, prepare the calibrated masks separately using [CARRADA-RAC](https://github.com/zlw9161/CARRADA-RAC). The dataset and labels are excluded from the repository.

## Files

The value of --data is the directory that contains the sequence subdirectories. The following paths are relative to that directory. Replace SEQ by the actual sequence name and 000004 by the frame stem. Filenames in the three views must share the same numeric stems, including padding.

| Path | Content |
| --- | --- |
| data_seq_ref.json | Mapping from sequence names to records with a split field |
| SEQ/adc_ts_SEQ.txt | One integer ADC timestamp per line, nanoseconds, line zero corresponds to frame 0 |
| SEQ/range_angle_processed/000004.npy | RA, 256 × 256 |
| SEQ/range_doppler_processed/000004.npy | RD, 256 × 64 |
| SEQ/angle_doppler_processed/000004.npy | AD, 256 × 64 |
| SEQ/annotations/dense/000004/range_angle.npy | Original RA labels |
| SEQ/annotations/dense/000004/range_doppler.npy | Original RD labels |
| SEQ/new_annotations/dense/000004/range_angle.npy | RAC RA labels |
| SEQ/new_annotations/dense/000004/range_doppler.npy | RAC RD labels |

The loader reads a single protocol per run. It never silently replaces missing calibrated labels with the original labels. To use an alternative source, set signals to "raw" in the JSON config. This selects the three directories ending in _raw. Each file must contain a real-valued map in the original orientation. Do not pass complex ADC data or pre-flip any axis.

A map uses the shape shown in the table. A dense mask can be a class-index array of that shape or four binary channel masks with the class axis first or last. Class IDs are 0 background, 1 pedestrian, 2 cyclist, 3 car. The default ignore values are 255 and -1. Multi-hot conflicts and pixels without any active class in a four-channel mask are ignored. Encode valid background explicitly. The reader requires only the current frame's RA and RD masks.

## Splits and time

The default split field accepts Train, Validation or Test. An optional **splits.json** overrides data_seq_ref.json completely. Keep sequences disjoint. Here is an example schema using illustrative names.

~~~json
{
  "train": ["sequence_A", "sequence_B"],
  "val": ["sequence_C"],
  "test": ["sequence_D"]
}
~~~

Every contiguous five-frame window in a selected sequence is used. A gap discards each window spanning the gap. The first possible prediction for files 000000 through 000004 is 000004. No random frame-level split or fixed frame rate is inferred. If your experiment used a different sequence selection, record it in splits.json.

An optional SEQ/adc_times.csv overrides the native timestamp file. This is useful when the selected recording's frame IDs do not index the timestamp file directly. Provide real ADC sampling times, in seconds, using unique frame IDs. The example below only illustrates the schema.

~~~csv
frame,seconds
000000,1.000
000001,1.099
000002,1.201
000003,1.301
000004,1.401
~~~

The native nanosecond parser takes differences as integers before converting to positive relative seconds. Absent CSV entries are invalid times. Nonpositive, nonfinite or nonincreasing times invalidate each affected suffix. With no valid history, motion evidence is zero and view compatibility remains active. A missing time file is an error.

Run **check-data** before training. It checks sequence ownership, identifiers, file presence, timestamp histories and the first window's shapes in each split. Arrays in subsequent windows are checked when read. Investigate unexpectedly high invalid counts before starting a long run.

## Single-window NPZ interface

Use **export** to build a window from a sequence. To supply your own precomputed views, package five frames ordered oldest to newest. The shapes are [5, 256, 256] for RA and [5, 256, 64] for RD and AD. Supply five positive ADC timestamps in seconds as float64 values.

~~~python
import numpy as np

np.savez_compressed(
    "window.npz", ra=ra, rd=rd, ad=ad, timestamps=np.asarray(adc_seconds, dtype=np.float64)
)
~~~

The predict and benchmark commands read these four arrays only. Results contain ra_prob and rd_prob in native [4,H,W] coordinates, ra_class and rd_class in [H,W], plus base, nominal, score and accept arrays for the full model. Outside the shared domain the final and nominal distributions equal the base, acceptance is false, and the unused score is zero. Output paths use the .npz extension.

## Instance metrics

Use the optional **--instances** argument with the frame-oriented dense JSON for the same protocol. The hierarchy is sequence → zero-padded frame ID → instance ID → range_angle or range_doppler. Each view stores a label and a dense list of [row, column] coordinates. Missing instance views or incompatible labels should be inspected. Empty masks are counted separately. This file is used only during evaluation. For RAC, choose the corresponding new_annotations_frame_oriented.json when available.

The evaluator doubles the tight pixel-edge box about its center, rounds outward, clips at the map boundary and excludes invalid pixels and other instances of the same class. Each instance frame contributes one local IoU per view. The group names use nominal displacement in bins and overlap in registered range. Invalid time windows are separated in the displacement report.

## Format references

The implementation follows the public interfaces for [sequence splits](https://github.com/valeoai/MVRSS/blob/master/mvrss/loaders/dataset.py), [view and mask paths](https://github.com/valeoai/MVRSS/blob/master/mvrss/loaders/dataloaders.py), [ADC timestamps](https://github.com/valeoai/carrada_dataset/blob/master/carrada_dataset/annotation_generators/rd_points_generator.py) and [calibrated annotations](https://github.com/zlw9161/CARRADA-RAC/tree/main/carrada_dataset/scripts). Public datasets can be repackaged in different layouts. Validate against your local release before comparing scores.
