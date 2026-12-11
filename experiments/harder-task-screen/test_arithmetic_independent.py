"""Independent arithmetic semantics, exact witnesses and parser regressions."""
import importlib.util
import io
import itertools
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent / "neural-program-compile-v2"


def load(name, filename):
    specification = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


runtime = load("independent_arithmetic_runtime", "runtime.py")
circuit = load("independent_arithmetic_circuit", "circuit.py")


def scalar_step(state, opcode, operand, width, variant):
    modulus = 2 ** width
    signed = variant == "signed"

    def value(raw):
        string = format(int(raw), f"0{width}b")
        return int(raw) - modulus if signed and string[0] == "1" else int(raw)

    a, b, flag = map(int, state)
    left, right, argument = value(a), value(b), value(operand)
    if opcode == 0:
        return int(operand), b, flag
    if opcode == 2:
        divisor = abs(argument) + 1
        quotient = int(left / divisor)
        remainder = left - quotient * divisor
        assert abs(remainder) < divisor
        assert remainder == 0 or (remainder < 0) == (left < 0)
        return quotient % modulus, remainder % modulus, int(remainder == 0)
    if opcode == 1:
        result = left * right + argument
    else:
        result = left * argument + right if flag else left + argument
        b = (b + 1) % modulus
    minimum, maximum = (-modulus // 2, modulus // 2 - 1) if signed else (0, modulus - 1)
    return result % modulus, b, int(not minimum <= result <= maximum)


@pytest.mark.parametrize("variant", ["unsigned", "signed"])
def test_three_bit_runtime_and_compiler_exhaustively(variant):
    width = 3
    rows = np.array(list(itertools.product(range(8), range(8), range(2), range(4), range(8))))
    expected = np.asarray([scalar_step(row[:3], row[3], row[4], width, variant) for row in rows])
    np.testing.assert_array_equal(runtime.step(rows[:, :3], rows[:, 3], rows[:, 4], width, variant), expected)
    layers, _ = circuit.compile_reference(width, variant)
    values = runtime.forward(runtime.prepare(layers), runtime.encode(rows[:, :3], rows[:, 3], rows[:, 4], width))
    np.testing.assert_array_equal(runtime.decode(values, width), expected)
    np.testing.assert_array_equal(values, runtime.encode(expected, np.zeros(len(rows), dtype=int), np.zeros(len(rows), dtype=int), width)[:, :2*width+1])


@pytest.mark.parametrize("variant", ["unsigned", "signed"])
def test_eight_bit_arithmetic_boundaries_and_exact_float32(variant):
    width = 8
    boundary = [0, 1, 2, 3, 127, 128, 129, 254, 255]
    rows = np.array(list(itertools.product(boundary, boundary, range(2), range(4), boundary)))
    expected = np.asarray([scalar_step(row[:3], row[3], row[4], width, variant) for row in rows])
    layers, _ = circuit.compile_reference(width, variant)
    layers = runtime.prepare(layers)
    values = runtime.encode(rows[:, :3], rows[:, 3], rows[:, 4], width).astype(np.float32)
    for index, (weights, bias) in enumerate(layers):
        weights = weights.astype(np.float32)
        values = (weights @ values.T).T + bias.astype(np.float32)
        if index < len(layers) - 1:
            values = np.maximum(values, 0)
    np.testing.assert_array_equal(runtime.step(rows[:, :3], rows[:, 3], rows[:, 4], width, variant), expected)
    np.testing.assert_array_equal(runtime.decode(values, width), expected)
    assert set(np.unique(values)) <= {0.0, 1.0}


@pytest.mark.parametrize("variant", ["unsigned", "signed"])
def test_all_eight_bit_divisors_and_numerators(variant):
    pairs = np.array(list(itertools.product(range(256), range(256))))
    states = np.column_stack([pairs[:, 0], np.zeros(len(pairs), dtype=int), np.ones(len(pairs), dtype=int)])
    opcodes = np.full(len(pairs), 2)
    actual = runtime.step(states, opcodes, pairs[:, 1], 8, variant)
    expected = np.asarray([scalar_step(state, 2, operand, 8, variant) for state, operand in zip(states, pairs[:, 1])])
    np.testing.assert_array_equal(actual, expected)


def test_archive_roundtrip_and_reject_object_parameters(tmp_path):
    layers, stats = circuit.compile_reference(2)
    contract = runtime.spec(2, "unsigned", stats["hidden_widths"])
    answer = tmp_path / "answer.npz"
    runtime.save_answer(answer, layers)
    decoded = runtime.parse_answer(answer, contract)
    for original, restored in zip(layers, decoded):
        np.testing.assert_array_equal(original[0], restored[0])
        np.testing.assert_array_equal(original[1], restored[1])
    with np.load(answer, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    arrays["w_000"] = arrays["w_000"].astype(object)
    np.savez_compressed(answer, **arrays)
    with pytest.raises(ValueError):
        runtime.parse_answer(answer, contract)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1025.0])
def test_archive_rejects_nonfinite_and_oversized_parameters(tmp_path, bad):
    layers, stats = circuit.compile_reference(2)
    layers[0][0][0, 0] = bad
    answer = tmp_path / "answer.npz"
    runtime.save_answer(answer, layers)
    with pytest.raises(ValueError):
        runtime.parse_answer(answer, runtime.spec(2, "unsigned", stats["hidden_widths"]))


@pytest.mark.parametrize("sparse", [False, True])
def test_finite_parameters_cannot_silently_overflow_to_binary_outputs(sparse):
    matrix = np.full((2, 2), 1024.0)
    if sparse:
        matrix = runtime.sparse.csr_matrix(matrix)
    layers = [(matrix, np.zeros(2)) for _ in range(100)]
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="nonfinite"):
            runtime.forward(layers, np.ones((1, 2)))


def test_array_header_cannot_request_unbounded_allocation(tmp_path):
    layers, stats = circuit.compile_reference(2)
    contract = runtime.spec(2, "unsigned", stats["hidden_widths"])
    answer = tmp_path / "answer.npz"
    runtime.save_answer(answer, layers)
    with zipfile.ZipFile(answer) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(stream, {"descr": "<f8", "fortran_order": False, "shape": (10**9, 10**9)})
    members["w_000.npy"] = stream.getvalue()
    with zipfile.ZipFile(answer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError):
        runtime.parse_answer(answer, contract)
