"""Explicitly privileged fixed sparse-gradient feasibility constructor."""
import time

import numpy as np

from graph_runtime import PROTOCOL, evaluate, project, states
from graph_sequences import SequenceSampler
from graph_training import torch_model


def schedule_candidates(weights, graph, seed, schedule):
    import torch

    if schedule not in PROTOCOL["reference"]["schedules"]:
        raise ValueError(schedule)
    config = PROTOCOL["reference"]
    rnn, head = torch_model(seed, graph, weights)
    for parameter in list(rnn.parameters()) + list(head.parameters()):
        parameter.requires_grad_(False)
    parameter = rnn.weight_hh_l0
    parameter.requires_grad_(True)
    original = parameter.detach().clone()
    optimizer = torch.optim.Adam([parameter], lr=config["learning_rate"])
    rng = np.random.default_rng(seed)
    sampler = SequenceSampler(graph)
    candidates = []
    for step in range(config["steps"]):
        length = config["curriculum_lengths"][min(step // config["steps_per_length"], len(config["curriculum_lengths"]) - 1)]
        uniform = rng.integers(2, size=(config["uniform_batch_size"], length))
        n_never = min(config["never_batch_size"], sampler.support_count(length, "never"))
        never = sampler.sample(int(rng.integers(2**31)), n_never, length, "never")
        symbols = np.concatenate((uniform, never))
        expected = torch.from_numpy(states(symbols, graph, True))
        logits = head(rnn(torch.from_numpy(np.eye(2, dtype=np.float32)[symbols]))[0])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), expected.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter], config["gradient_norm_clip"])
        optimizer.step()
        budget = 16 if schedule == "immediate" or step >= 1600 else max(16, 128 - 16 * (step // 200))
        with torch.no_grad():
            delta = project((parameter - original).detach().numpy(), budget)
            parameter.copy_(original + torch.from_numpy(delta))
        if budget == 16 and (step + 1) % config["checkpoint_interval"] == 0:
            candidates.append({"schedule": schedule, "step": step + 1,
                               "delta": project((parameter - original).detach().numpy()).copy()})
    return candidates


def fit_reference(weights, graph, training_seed, evaluation):
    started = time.monotonic()
    pool = [{"schedule": "no_op", "step": 0, "scale": 1.0, "delta": np.zeros_like(weights["W_hh"])}]
    config = PROTOCOL["reference"]
    for index, schedule in enumerate(config["schedules"]):
        candidates = schedule_candidates(weights, graph, training_seed + config["seed_offset"] + index, schedule)
        for candidate in candidates:
            for scale in config["scales"]:
                pool.append({**candidate, "scale": scale, "delta": project(candidate["delta"] * scale)})
    scores = [evaluate(weights, graph, candidate["delta"], evaluation) for candidate in pool]
    selected = max(range(len(pool)), key=lambda index: scores[index]["reward"])
    winner = pool[selected]
    return winner["delta"], {"canary": PROTOCOL["canary"], "candidate_count": len(pool),
                              "selected_index": selected, "selection": {key: value for key, value in winner.items() if key != "delta"},
                              "score": scores[selected], "seconds": time.monotonic() - started,
                              "uses_hidden_scored_labels_for_selection": True,
                              "gradient_fit_uses_scored_string_arrays": False,
                              "claim": "best verified candidate in fixed union, not an exact optimum"}
