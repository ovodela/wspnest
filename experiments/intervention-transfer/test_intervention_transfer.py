import importlib.util
from pathlib import Path

import numpy as np
import torch


spec = importlib.util.spec_from_file_location("intervention_transfer_prototype", Path(__file__).with_name("prototype.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def identity_classifier():
    network = module.Network(8, 8)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.first.weight[:, 4:12] = torch.eye(8)
        network.second.weight[:] = torch.eye(8)
        network.head.weight[:] = torch.eye(8)
    network.requires_grad_(False)
    return network


def contract():
    return {"noise": 0.0, "target_row_budget": 3, "max_row_relative_l2": 1.0,
            "max_preservation_change": 0.05}


def test_transferred_intervention_and_noop_score_real_behavior():
    source, target = identity_classifier(), identity_classifier()
    data = module.population(source, target, [1, 2, 3], 59, 1024, contract())
    delta = torch.zeros((8, 9))
    null = module.score(target, delta, data, contract())
    assert null["reward"] == 0.0
    assert all(context["n_effect"] > 0 for context in null["contexts"])
    delta[[1, 2, 3], [1, 2, 3]] = -1
    result = module.score(target, delta, data, contract())
    assert result["reward"] == 1.0
    assert all(context["preservation_change"] == 0.0 for context in result["contexts"])
    delta[4, 4] = -1
    assert not module.score(target, delta, data, contract())["valid"]


def test_legal_but_destructive_patch_fails_preservation_gate():
    source, target = identity_classifier(), identity_classifier()
    data = module.population(source, target, [1, 2, 3], 59, 1024, contract())
    delta = torch.zeros((8, 9))
    delta[[1, 2, 4], [1, 2, 4]] = -1
    result = module.score(target, delta, data, contract())
    assert result["valid"]
    assert result["min_effect_recovery"] > 0
    assert result["reward"] == 0.0
    assert not result["guard_ok"]


def test_patch_forward_matches_independent_numpy_and_nonfinite_rejected():
    torch.manual_seed(81)
    target = module.Network(11, 8)
    x, _, _ = module.examples(42, 32)
    delta = torch.zeros((8, 12))
    delta[3] = torch.linspace(-0.1, 0.1, 12)
    w = {name: parameter.detach().numpy() for name, parameter in target.state_dict().items()}
    first = np.maximum(x @ w["first.weight"].T + w["first.bias"], 0)
    second = np.maximum(first @ (w["second.weight"] + delta.numpy()[:, :-1]).T
                        + w["second.bias"] + delta.numpy()[:, -1], 0)
    expected = second @ w["head.weight"].T + w["head.bias"]
    actual = target(torch.from_numpy(x), delta=delta).detach().numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    delta[0, 0] = float("nan")
    assert not module.legal(delta, target, contract())
