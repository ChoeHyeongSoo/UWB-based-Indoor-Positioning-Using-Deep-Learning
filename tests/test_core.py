import numpy as np
import pandas as pd
import pytest
import torch

from uwb_positioning import config
from uwb_positioning.features import Standardizer, make_windows
from uwb_positioning.geometry import path_error, project_to_path
from uwb_positioning.inference import Predictor, save_bundle
from uwb_positioning.models import build_model
from uwb_positioning.preprocess import detect_outliers, label_session
from uwb_positioning.serial_io import SessionWriter, parse_line, replay_samples
from uwb_positioning.trilateration import trilaterate_2d

LINE = ("116D[0.00,0.00,2.02]=4.83 C4A7[0.00,6.48,2.02]=2.00 "
        "1104[4.00,0.00,2.02]=5.77 1374[4.00,6.48,2.02]=3.81 le_us=2576 est[0.73,4.72,1.33,57]\r\n")


# --- serial parsing -------------------------------------------------------

def test_parse_line_orders_features_by_config():
    sample = parse_line(LINE)
    assert sample.features().tolist() == [4.83, 2.00, 5.77, 3.81]
    assert sample.est[:3] == (0.73, 4.72, 1.33)


def test_parse_line_is_independent_of_anchor_order_on_the_wire():
    shuffled = "1374[4.00,6.48,2.02]=3.81 116D[0.00,0.00,2.02]=4.83 1104[4,0,2]=5.77 C4A7[0,6.48,2]=2.00"
    sample = parse_line(shuffled)
    assert sample.features().tolist() == [4.83, 2.00, 5.77, 3.81]
    assert sample.est is None


def test_parse_line_missing_anchor_and_noise():
    assert parse_line("dwm> les") is None
    partial = parse_line("116D[0.00,0.00,2.02]=4.83 C4A7[0.00,6.48,2.02]=2.00")
    assert partial.features() is None


def test_session_writer_round_trips_through_replay(tmp_path):
    path = tmp_path / "s.csv"
    with SessionWriter(path) as w:
        assert w.write(parse_line(LINE), t=1.0)
        assert not w.write(parse_line("116D[0,0,2]=4.83"))
    (sample,) = list(replay_samples(path))
    assert sample.features().tolist() == [4.83, 2.00, 5.77, 3.81]
    assert sample.est == (0.73, 4.72, 1.33)


# --- geometry -------------------------------------------------------------

SQUARE = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]])


def test_project_to_path():
    pts = np.array([[1.0, 0.5], [-1.0, 1.0], [3.0, 3.0], [0.0, 1.0]])
    nearest, dist = project_to_path(pts, SQUARE)
    np.testing.assert_allclose(nearest, [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [0.0, 1.0]])
    np.testing.assert_allclose(dist, [0.5, 1.0, np.sqrt(2), 0.0])
    np.testing.assert_allclose(path_error(pts, SQUARE), dist)


# --- trilateration --------------------------------------------------------

def test_trilateration_recovers_position_from_slant_ranges():
    rng = np.random.default_rng(0)
    tags = np.column_stack([rng.uniform(0, 4, 50), rng.uniform(0, 6.48, 50), rng.uniform(0.2, 1.8, 50)])
    anchors = np.array([[a.x, a.y, a.z] for a in config.ANCHORS])
    d = np.linalg.norm(tags[:, None, :] - anchors[None, :, :], axis=2)
    np.testing.assert_allclose(trilaterate_2d(d, config.ANCHOR_XY), tags[:, :2], atol=1e-9)


# --- preprocessing --------------------------------------------------------

def test_detect_outliers_flags_far_points():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal([0, 0], 0.05, (200, 2)), rng.normal([5, 5], 0.05, (200, 2))])
    pts[0] = [1.5, 1.5]
    mask = detect_outliers(pts, n_clusters=2, seed=0)
    assert mask[0]
    assert mask.mean() < 0.1


def test_label_session_adds_labels_on_the_path():
    rng = np.random.default_rng(1)
    n = 300
    raw = pd.DataFrame(rng.uniform(1, 8, (n, 4)), columns=config.DISTANCE_COLUMNS)
    raw["est_x"] = rng.uniform(0, 4, n)
    raw["est_y"] = rng.uniform(0, 6.48, n)
    out = label_session(raw, n_clusters=5)
    assert len(out) == n and out["is_outlier"].dtype == bool
    np.testing.assert_allclose(path_error(out[["gt_x", "gt_y"]].to_numpy(), config.PATH_VERTICES), 0, atol=1e-12)
    with pytest.raises(ValueError):
        label_session(raw.drop(columns=["est_x"]))


# --- features -------------------------------------------------------------

def test_standardizer_round_trip():
    data = np.random.default_rng(0).normal(3, 2, (100, 4))
    s = Standardizer.from_dict(Standardizer.fit(data).to_dict())
    np.testing.assert_allclose(s.transform(data).mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(s.inverse_transform(s.transform(data)), data)


def test_make_windows():
    x = np.arange(12).reshape(6, 2)
    w = make_windows(x, 3)
    assert w.shape == (4, 3, 2)
    np.testing.assert_array_equal(w[0], x[:3])
    np.testing.assert_array_equal(w[-1], x[3:])
    assert make_windows(x, 7).shape == (0, 7, 2)


# --- inference ------------------------------------------------------------

@pytest.mark.parametrize("kind", ["dnn", "lstm"])
def test_stream_matches_batch_and_uses_saved_scalers(tmp_path, kind):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    kwargs = {"input_size": 4, "hidden_size": 8, "output_size": 2}
    x_scaler = Standardizer(np.array([4.0, 4.0, 5.0, 5.0]), np.array([1.5, 1.6, 1.7, 1.8]))
    y_scaler = Standardizer(np.array([2.0, 3.0]), np.array([0.9, 1.2]))
    model = build_model(kind, **kwargs)
    path = tmp_path / "m.pt"
    save_bundle(path, model, kind, kwargs, x_scaler, y_scaler, seq_length=5)

    predictor = Predictor.load(path)
    d = rng.uniform(1, 8, (30, 4))
    batch = predictor.predict(d)

    stream = predictor.stream()
    streamed = [stream.push(row) for row in d]
    warmup = predictor.seq_length - 1
    assert all(s is None for s in streamed[:warmup])
    assert np.isnan(batch[:warmup]).all() and not np.isnan(batch[warmup:]).any()
    np.testing.assert_allclose(np.array(streamed[warmup:]), batch[warmup:], atol=1e-5)

    # the bundle's scalers are what turn the raw network output into metres
    model.eval()
    scaled = x_scaler.transform(d)
    inp = scaled[-predictor.seq_length:][None] if kind == "lstm" else scaled[-1:]
    with torch.no_grad():
        raw_out = model(torch.as_tensor(inp, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(batch[-1], y_scaler.inverse_transform(raw_out)[0], atol=1e-5)
