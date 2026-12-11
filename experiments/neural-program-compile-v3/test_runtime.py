"""Archive validation and numeric failure regressions for the eight-bit runtime."""
import importlib.util
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("arithmetic_v3_runtime", Path(__file__).with_name("runtime.py"))
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


def specimen(dtype=np.float64):
    spec = runtime.spec(2, "unsigned", [8, 8])
    rng = np.random.default_rng(19)
    layers = [(rng.normal(size=shape).astype(dtype), rng.normal(size=shape[0]).astype(dtype))
              for shape in runtime.layer_shapes(spec)]
    return spec, layers


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dense_numeric_roundtrip(tmp_path, dtype):
    spec, layers = specimen(dtype)
    path = tmp_path / "answer.npz"
    runtime.save_answer(path, layers)
    actual = runtime.parse_answer(path, spec)
    for original, restored in zip(layers, actual):
        for x, y in zip(original, restored):
            np.testing.assert_array_equal(x, y)
    x = np.ones((7, 11))
    np.testing.assert_allclose(runtime.forward(actual, x), runtime.forward(layers, x))


def test_bad_zip_is_invalid(tmp_path):
    spec, _ = specimen()
    path = tmp_path / "answer.npz"
    path.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="malformed numeric archive"):
        runtime.parse_answer(path, spec)


def test_header_shape_rejected_before_numpy_allocation(tmp_path, monkeypatch):
    spec, layers = specimen()
    good = tmp_path / "good.npz"
    runtime.save_answer(good, layers)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False, "shape": (2**50, 2**50)})
    bad = tmp_path / "bad.npz"
    with zipfile.ZipFile(good) as source, zipfile.ZipFile(bad, "w") as target:
        for name in source.namelist():
            target.writestr(name, header.getvalue() if name == "w_000.npy" else source.read(name))
    def unexpected_load(*args, **kwargs):
        raise AssertionError("np.load reached before malformed header rejection")
    monkeypatch.setattr(np, "load", unexpected_load)
    with pytest.raises(ValueError, match="bad array header"):
        runtime.parse_answer(bad, spec)


def test_duplicate_archive_member_rejected(tmp_path):
    spec, layers = specimen()
    path = tmp_path / "answer.npz"
    runtime.save_answer(path, layers)
    with zipfile.ZipFile(path, "a") as archive:
        data = archive.read("w_000.npy")
        with pytest.warns(UserWarning):
            archive.writestr("w_000.npy", data)
    with pytest.raises(ValueError, match="duplicate archive"):
        runtime.parse_answer(path, spec)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1024.00001])
def test_parameter_bounds_and_finiteness(tmp_path, value):
    spec, layers = specimen()
    layers[0][0][0, 0] = value
    path = tmp_path / "answer.npz"
    runtime.save_answer(path, layers)
    with pytest.raises(ValueError, match="nonfinite or out-of-bound"):
        runtime.parse_answer(path, spec)


def test_archive_size_guard(tmp_path):
    spec, _ = specimen()
    path = tmp_path / "answer.npz"
    with path.open("wb") as stream:
        stream.truncate(536870913)
    with pytest.raises(ValueError, match="512MiB"):
        runtime.parse_answer(path, spec)


def test_finite_parameters_can_overflow_activations():
    layers = [(np.full((4, 4), 1024.0), np.zeros(4)) for _ in range(100)]
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError, match="nonfinite network activation"):
        runtime.forward(layers, np.ones((1, 4)))
