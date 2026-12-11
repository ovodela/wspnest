"""Validate only the public larger-glyph forward utility and tensor shapes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "public_model.py"
EXPECTED_PUBLIC_SHA256 = "52547f2d3ff7b94747a75ff4b3b14cada94775a19da6551128c2af0b1488bc16"
assert hashlib.sha256(PUBLIC.read_bytes()).hexdigest() == EXPECTED_PUBLIC_SHA256
spec = importlib.util.spec_from_file_location("larger_public_model", PUBLIC)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rng = np.random.default_rng(20261211)
weights = {
    "W_conv1": rng.normal(0, .05, (48, 11, 7)).astype(np.float32),
    "b_conv1": rng.normal(0, .05, (48,)).astype(np.float32),
    "W_conv2": rng.normal(0, .05, (48, 3, 48)).astype(np.float32),
    "b_conv2": rng.normal(0, .05, (48,)).astype(np.float32),
    "W_ctc": rng.normal(0, .05, (48, 13)).astype(np.float32),
    "b_ctc": rng.normal(0, .05, (13,)).astype(np.float32),
}
images = rng.random((2, 11, 60), dtype=np.float32)
logits = module.forward_ocr(weights, images)
assert logits.shape == (2, 54, 13) and np.isfinite(logits).all()
assert module.sample_secondary_script(np.random.default_rng(4)).shape == (12, 9, 7)
torch.set_num_threads(1)
tensors = {name: torch.from_numpy(value) for name, value in weights.items()}
hidden = torch.relu(F.conv2d(torch.from_numpy(images)[:, None], tensors['W_conv1'][:, None], tensors['b_conv1'])).squeeze(2)
hidden = torch.relu(F.conv1d(hidden, tensors['W_conv2'].permute(0, 2, 1), tensors['b_conv2'], padding=1))
independent = (hidden.transpose(1, 2) @ tensors['W_ctc'] + tensors['b_ctc']).numpy()
np.testing.assert_allclose(logits, independent, rtol=1e-5, atol=1e-6)
print(json.dumps({"public_model_sha256": EXPECTED_PUBLIC_SHA256, "logits_shape": list(logits.shape),
                  "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest(),
                  "predictions_sha256": hashlib.sha256(logits.argmax(-1).tobytes()).hexdigest(),
                  "independent_torch_max_absolute_error": float(np.max(np.abs(logits-independent))),
                  "numpy": np.__version__, "torch": torch.__version__, "status": "pass"}, sort_keys=True))
