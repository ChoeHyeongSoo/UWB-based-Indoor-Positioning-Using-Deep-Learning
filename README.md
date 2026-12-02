# UWB-based-Indoor-Positioning-Using-Deep-Learning

Research of UWB based indoor positioning using deep learning.

- Deep learning methods for UWB localization
- Compare ML with HW, especially DNN & LSTM with trilateration
- Real-time model inference using DWM-1000

## Layout

```
uwb_positioning/   library: site config, serial parsing, preprocessing, models, inference
scripts/           collect -> preprocess -> train -> evaluate -> realtime
data/hw/raw/       recorded sessions (ranges to 4 anchors + the module's own estimate)
data/hw/processed/ labelled sessions (ground truth on the reference path, outlier flags)
artifacts/         trained model bundles (weights + scalers + window length + anchor order)
tests/             pytest suite
legacy/            original research scripts (simulation, MATLAB, experiments), kept for reference
```

The test site (anchor ids and positions, the rectangle the tag was carried
along, serial port) is described once in `uwb_positioning/config.py`.

## Setup

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Pipeline

```
# 1. record ranges from the tag (needs the hardware)
python scripts/collect.py data/hw/raw/session_02.csv --port COM4

# 2. label: snap the module estimate onto the reference path, flag outliers
python scripts/preprocess.py data/hw/raw/session_01.csv

# 3. train (writes artifacts/dnn.pt, artifacts/lstm.pt)
python scripts/train.py --model dnn
python scripts/train.py --model lstm

# 4. compare module estimate / trilateration / DNN / LSTM on the hold-out
python scripts/evaluate.py artifacts/dnn.pt artifacts/lstm.pt

# 5. real-time positioning with a live plot
python scripts/realtime.py artifacts/lstm.pt --port COM4
```

Without the hardware, step 5 can play back a recording through the same code path:

```
python scripts/realtime.py artifacts/lstm.pt --replay data/hw/raw/session_01.csv
python scripts/realtime.py artifacts/lstm.pt --replay data/hw/raw/session_01.csv --no-plot --out out.csv
```

## How it works

- **Input**: the range (m) to each of the four anchors, in the order given by `config.ANCHORS`.
- **Label**: there is no independent position reference, so the label is the module's own
  estimate projected onto the rectangle the tag was carried along. Samples whose estimate is far
  from its k-means cluster centre (mean + 2 std) are flagged as outliers and not trained on.
- **Split**: the recording is a time series, so the last 20 % is held out (no random split).
  Scalers are fitted on the training part only and stored in the model bundle.
- **Metric**: shortest distance from the predicted position to the reference path. It measures
  how far a prediction is off the path, not where along the path it is.
- **Models**: `dnn` maps one sample to (x, y); `lstm` uses the last 10 samples.

## Results

Hold-out: last 20 % of `session_01` (5,343 samples). Errors in metres.

| Method | Path error, mean | Path error, RMSE | Path error, 95th pct | Distance to label, mean |
|---|---|---|---|---|
| Module estimate | 0.132 | 0.163 | 0.306 | 0.132 |
| Trilateration (least squares) | 0.118 | 0.173 | 0.334 | 0.199 |
| DNN | 0.013 | 0.019 | 0.034 | 0.052 |
| LSTM | 0.013 | 0.018 | 0.036 | 0.048 |

Read these with the label in mind: the models are trained to output points on the reference
path, so a small path error is expected by construction. "Distance to label" also counts error
along the path, but the label itself comes from the module estimate. A recording with an
independent position reference is needed to claim an absolute accuracy gain.

![Hold-out positions of each method against the reference path](docs/holdout.png)

Reproduce the table with `python scripts/evaluate.py artifacts/dnn.pt artifacts/lstm.pt` and the
figure with `python scripts/plot_holdout.py artifacts/dnn.pt artifacts/lstm.pt`.

## References

1. [Accurate Indoor Positioning for UWB-Based Personal Devices Using Deep Learning](https://ieeexplore.ieee.org/document/10054386)
2. [Research on UWB positioning trajectory prediction based on LSTM](https://ieeexplore.ieee.org/document/9512882)
3. [UWB Indoor Localization Using Deep Learning LSTM Networks](https://www.mdpi.com/2076-3417/10/18/6290)
