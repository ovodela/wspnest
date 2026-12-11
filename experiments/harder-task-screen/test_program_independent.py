"""Independent scalar semantics and scorer tests for neural program synthesis."""
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent / "neural-program-compile"
spec = importlib.util.spec_from_file_location("independent_neural_program_runtime", ROOT / "runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def bits(value, width):
    return [int(character) for character in format(value, f"0{width}b")[::-1]]


def integer(values):
    return sum(value * (2 ** i) for i, value in enumerate(values))


def scalar_step(state, opcode, operand, contract):
    a, b, flag = (int(value) for value in state)
    width = contract["bits"]
    modulus = 2 ** width
    aa, bb, xx = bits(a, width), bits(b, width), bits(operand, width)
    xor = lambda left, right: int(left != right)
    if opcode == 0:
        return operand, b, flag
    if contract["variant"] == "alu":
        if opcode == 1:
            value = a + b + operand
            return value % modulus, b, int(value >= modulus)
        if opcode == 2:
            value = b - a - operand
            return a, value % modulus, int(value < 0)
        if opcode == 3:
            return min(a, b), max(a, b), int(a > b)
        if opcode == 4:
            shift = operand % width
            result = aa[-shift:] + aa[:-shift] if shift else aa
            return integer(result), b, aa[-1]
        if opcode == 5:
            return a, integer([xor(xor(x, y), z) for x, y, z in zip(aa, bb, xx)]), flag
        if opcode == 6:
            return min(a, operand), max(b, operand), int(a < operand)
        if opcode == 7:
            return (b, integer([xor(x, z) for x, z in zip(aa, xx)]), sum(xx) % 2) if flag else (a, b, sum(xx) % 2)
    else:
        if opcode == 1:
            tapbits = bits(contract["taps"], width)
            feedback = (sum(x * tap for x, tap in zip(aa, tapbits)) + xx[0]) % 2
            return integer([feedback] + aa[:-1]), b, aa[-1]
        if opcode == 2:
            rotated = [aa[-1]] + aa[:-1]
            result = [xor(xor(x, y), z) for x, y, z in zip(bb, rotated, xx)]
            return a, integer(result), sum(result) % 2
        if opcode == 3:
            value = a + b + flag
            return a, value % modulus, int(value >= modulus)
        if opcode == 4:
            return (b if flag else operand), b, aa[0]
        if opcode == 5:
            return (b, a, 1) if sum(aa) > sum(bb) else (a, b, 0)
        if opcode == 6:
            return integer(list(reversed(aa))), integer([xx[0]] + bb[:-1]), bb[-1]
        if opcode == 7:
            return (0, a, 1) if sum(xx) % 2 else (a, b, 0)
    raise AssertionError("unsupported opcode")


@pytest.mark.parametrize("variant", ["alu", "bitstream"])
def test_exhaustive_two_bit_semantics_against_scalar_bit_lists(variant):
    contract = runtime.make_spec(variant, 2)
    rows = list(itertools.product(range(4), range(4), range(2), range(8), range(4)))
    values = np.asarray(rows)
    expected = np.asarray([scalar_step(row[:3], row[3], row[4], contract) for row in rows])
    actual = runtime.step_machine(values[:, :3], values[:, 3], values[:, 4], contract)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("variant", ["alu", "bitstream"])
@pytest.mark.parametrize("width", [3, 5, 8])
def test_random_larger_widths_against_scalar_interpreter(variant, width):
    contract = runtime.make_spec(variant, width)
    rng = np.random.default_rng(807 + width)
    states = np.column_stack([rng.integers(2**width, size=(1024, 2)), rng.integers(2, size=1024)])
    opcodes, operands = rng.integers(8, size=1024), rng.integers(2**width, size=1024)
    expected = np.asarray([scalar_step(state, op, x, contract) for state, op, x in zip(states, opcodes, operands)])
    np.testing.assert_array_equal(runtime.step_machine(states, opcodes, operands, contract), expected)


def empty_answer():
    return {"layers": [{"weights": [], "bias": []} for _ in range(4)]}


@pytest.mark.parametrize("entry", [[-1, 0, 1], [True, 0, 1], [0, 0, True], [0, 0, 1025], [0, 0, float("nan")]])
def test_sparse_parameters_reject_illegal_entries(entry):
    answer = empty_answer()
    answer["layers"][0]["weights"] = [entry]
    with pytest.raises(ValueError):
        runtime.parse_answer(json.dumps(answer), runtime.make_spec("alu", 2))


def test_duplicate_sparse_parameters_and_json_keys_rejected():
    answer = empty_answer()
    answer["layers"][0]["bias"] = [[0, 1], [0, 1]]
    with pytest.raises(ValueError):
        runtime.parse_answer(json.dumps(answer), runtime.make_spec("alu", 2))
    with pytest.raises(ValueError):
        runtime.parse_answer('{"layers": [], "layers": []}', runtime.make_spec("alu", 2))


def test_binary_feedback_threshold_is_explicit():
    values = np.array([[0.499999, 0.5, -1, 1024, 0.5]])
    assert runtime.decode_state(values, 2).tolist() == [[2, 2, 1]]


def test_missing_answer_scores_invalid_zero(tmp_path):
    item = tmp_path / "item.json"
    item.write_text(json.dumps({"spec": runtime.make_spec("alu", 2), "programs": {}}))
    details = runtime.score(tmp_path / "missing.json", item, tmp_path / "score")
    assert details["valid"] is False
    assert details["reward"] == 0


def load_compiler(monkeypatch):
    specification = importlib.util.spec_from_file_location("independent_program_compiler", ROOT / "compiler.py")
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, "runtime", runtime)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    return module


@pytest.mark.parametrize("variant", ["alu", "bitstream"])
def test_compiler_exhaustive_three_bit_truth_table(monkeypatch, variant):
    compiler = load_compiler(monkeypatch)
    contract = runtime.make_spec(variant, 3)
    layers, _ = compiler.compile_reference(contract)
    rows = np.array(list(itertools.product(range(8), range(8), range(2), range(8), range(8))))
    expected = np.asarray([scalar_step(row[:3], row[3], row[4], contract) for row in rows])
    encoded = runtime.encode_input(rows[:, :3], rows[:, 3], rows[:, 4], contract)
    output = runtime.forward(layers, encoded)
    np.testing.assert_array_equal(runtime.decode_state(output, 3), expected)
    np.testing.assert_array_equal(output, runtime.encode_state(expected, 3))


@pytest.mark.parametrize("variant", ["alu", "bitstream"])
def test_compiler_eight_bit_boundary_cases_float32(monkeypatch, variant):
    compiler = load_compiler(monkeypatch)
    contract = runtime.make_spec(variant, 8)
    layers, _ = compiler.compile_reference(contract)
    boundary = [0, 1, 2, 3, 127, 128, 129, 254, 255]
    rows = np.array(list(itertools.product(boundary, boundary, range(2), range(8), boundary)))
    expected = np.asarray([scalar_step(row[:3], row[3], row[4], contract) for row in rows])
    values = runtime.encode_input(rows[:, :3], rows[:, 3], rows[:, 4], contract).astype(np.float32)
    for index, (weights, bias) in enumerate(layers):
        values = values @ weights.astype(np.float32).T + bias.astype(np.float32)
        if index < 3:
            values = np.maximum(values, 0)
    np.testing.assert_array_equal(runtime.decode_state(values, 8), expected)
    np.testing.assert_array_equal(values, runtime.encode_state(expected, 8))
