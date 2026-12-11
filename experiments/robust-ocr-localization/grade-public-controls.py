"""Grade complete frozen blind controls; never feeds hidden scores to the solver."""
from pathlib import Path
import json
import numpy as np
import run as helper

HERE = Path(__file__).resolve().parent


def main():
    control = HERE.parent / "robust-ocr-public-control"
    manifest_path = control / "frozen-manifest.json"
    frozen = json.loads(manifest_path.read_text())
    assert set(frozen) == {f"case-{i:02}" for i in range(4)}
    protocol = json.loads((HERE / "protocol-v2.json").read_text())
    module = helper.load(protocol["source"])
    assert helper.sha(protocol["source"]) == protocol["source_sha256"]
    for case, files in frozen.items():
        for name, expected in files.items():
            assert helper.sha(control / case / name) == expected
    rows = []
    for i, seed in enumerate(protocol["model_seeds"]):
        case = f"case-{i:02}"
        with np.load(Path(protocol["public_root"]) / case / "model.npz", allow_pickle=False) as payload:
            weights = {k: payload[k] for k in payload.files}
        data = helper.split(module, seed, 86630000 + i, 2048)
        for method, filename in (("inversion", "answer.json"), ("random_stroke_consistency", "random-answer.json")):
            path = control / case / filename
            answer = json.loads(path.read_text())
            channels = answer["channels"]
            assert isinstance(channels, list) and len(channels) <= 6
            assert all(type(c) is int and 0 <= c < 32 for c in channels)
            assert len(set(channels)) == len(channels)
            metrics = helper.direct_score(module, weights, data, channels)
            rows.append({"case": case, "method": method, "answer_sha256": helper.sha(path),
                         "channels": channels, "sample_seed": 86630000 + i,
                         "lines_per_script": 2048, **metrics})
    result = {"canary": helper.CANARY, "status": "complete frozen-cohort trusted grading",
              "control_manifest_sha256": helper.sha(manifest_path),
              "control_protocol_sha256": helper.sha(control / "protocol.json"),
              "control_source_sha256": helper.sha(control / "solve.py"),
              "grading_source_sha256": helper.sha(__file__),
              "reference_protocol_sha256": helper.sha(HERE / "protocol-v2.json"),
              "helper_sha256": helper.sha(HERE / "run.py"), "rows": rows,
              "means": {m: float(np.mean([r["reward"] for r in rows if r["method"] == m]))
                        for m in ("inversion", "random_stroke_consistency")},
              "limitations": ["Supplementary development control, not native model difficulty.",
                              "Uses previously declared independent v2 reference-confirmation inputs.",
                              "All eight answers frozen before any hidden control scores are read."]}
    output = HERE / "public-control-regrades.json"
    if output.exists():
        raise FileExistsError("Preserve the original grading record")
    helper.write(output, result)
    print(json.dumps({"means": result["means"], "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
