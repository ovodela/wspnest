"""Check the blind control forward independently against the pinned trusted model."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
import run as helper


def main():
    here = Path(__file__).resolve().parent
    public_control = here.parent / "robust-ocr-public-control"
    spec = importlib.util.spec_from_file_location("blind_ocr", public_control / "solve.py")
    blind = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blind)
    protocol = json.loads((here / "protocol-v2.json").read_text())
    upstream = helper.load(protocol["source"])
    regrades = json.loads((here / "public-control-regrades.json").read_text())
    assert helper.sha(public_control / "solve.py") == regrades["control_source_sha256"]
    rows = []
    for i in range(4):
        public = Path(protocol["public_root"]) / f"case-{i:02}"
        weights = dict(np.load(public / "model.npz", allow_pickle=False))
        images = np.load(public / "standard.npy", allow_pickle=False)
        model = blind.Model(public / "model.npz")
        answers = [[], *[r["channels"] for r in regrades["rows"] if r["case"] == f"case-{i:02}"]]
        for channels in answers:
            with torch.no_grad():
                h = model.first(torch.tensor(images))
                h[:, channels, :] = 0
                actual = model.last(h).numpy()
            expected = upstream.forward_ocr(weights, images, channels)
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
            assert np.array_equal(actual.argmax(-1), expected.argmax(-1))
            assert blind.decode(actual.argmax(-1)) == upstream.ctc_greedy_decode(expected)
            rows.append({"case": i, "channels": channels,
                         "max_logit_error": float(np.abs(actual - expected).max()),
                         "frame_predictions_and_ctc_exact": True})
    out = {"canary": helper.CANARY, "status": "pass", "public_only_forward_comparisons": len(rows),
           "source_sha256": helper.sha(__file__), "control_source_sha256": helper.sha(public_control / "solve.py"),
           "trusted_source_sha256": helper.sha(protocol["source"]), "rows": rows,
           "scope": "No-op and both frozen ablation answers across all64 public lines in all4cases; no new search or model call."}
    helper.write(here / "public-control-parity.json", out)
    print(json.dumps({"status": "pass", "comparisons": len(rows),
                      "max_logit_error": max(r["max_logit_error"] for r in rows)}))


if __name__ == "__main__":
    main()
