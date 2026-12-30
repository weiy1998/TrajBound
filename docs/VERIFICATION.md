# Verification

## Unit tests

Run these commands from the project root after installation.

~~~bash
python -m trajbound params
python -m unittest discover -s tests -v
~~~

| Check | Coverage |
| --- | --- |
| Parameters | 375,268 RA + 375,268 RD + 375,200 AD + 13 + 13 = 1,125,762 |
| Geometry | Intersections, velocity sign, registration, boundary validity and interval containment |
| Transfer | Comparison of the class margin and stability statistic against exhaustive endpoint enumeration |
| Analytical case | Minimum margin −1/6 and stability statistic −0.025 |
| Gradients | Finite differences for the minimum-margin calculation |
| Data | Disjoint splits, timestamp precision, invalid cells and class conflicts |
| Metrics | Global and local semantic scores |
| Command interface | Benchmark requires the input window and model checkpoint |

## Dataset checks

Use the paths in [DATA.md](DATA.md) and the commands in the [README](../README.md). Run `check-data` for each annotation protocol. It checks file availability, temporal coverage and the first window in each split. Confirm the sequence assignments before training.

After training, evaluate the selected checkpoint on its corresponding test split. Use `export` and `predict` on one of those windows to compare its predictions with the evaluation output from `--dump`. Use the same input window, checkpoint and device when reporting repeated timing measurements.

The unit tests do not establish accuracy, inference latency or GPU memory consumption on CARRADA or CARRADA-RAC.
