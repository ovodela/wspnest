# Isolated direct-MJX hardware probe

This uses the four exact official Walker XML assets, not the Playground Python
package. The pinned `rss2025/pyproject.toml` currently requires Python >=3.12,
Brax >=0.14.2, MuJoCo/MJX >=3.7 and Warp >=1.20. Its README's Python >=3.10 claim
is stale. Do not ignore Python metadata or install that full package into the
Python 3.11 environment.

The standalone probe instead pins JAX/CUDA plugin/PJRT/jaxlib 0.5.3 and
MuJoCo/MJX 3.3.0. Official PyPI metadata requires Python >=3.10 for this JAX
stack and >=3.9 for MJX. MJX's dependency `mujoco>=3.3.0.dev0` accepts the exact
MuJoCo 3.3.0 pin. These packages operate directly on the model XML; no Brax,
Flax, Menagerie download, renderer or policy checkpoint is needed.

JAX CUDA-12 plugin metadata pulls pip-provided CUDA libraries, including NVCC
>=12.6.85 and cuDNN >=9.1,<10. The installed PyTorch `cu124` label does not
constrain this isolated environment. The actual reported driver 595.99.02 is
the relevant compatibility evidence, not the CUDA version bundled with Torch.
The resolver's complete installed versions must be retained after installation;
the direct scientific/runtime packages are pinned in requirements.txt.

Root-owned commands, with an already created dedicated Python 3.11 environment:

```sh
uv pip install --no-cache \
  --python /tmp/wspnest-contact-reference-20261213/venv/bin/python \
  -r /path/to/staged/hardware-preflight/requirements.txt

uv pip freeze --python /tmp/wspnest-contact-reference-20261213/venv/bin/python \
  > /path/to/fresh-installed-freeze.txt

XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_PYTHON_CLIENT_MEM_FRACTION=.75 \
JAX_DEFAULT_MATMUL_PRECISION=highest \
timeout 600 /tmp/wspnest-contact-reference-20261213/venv/bin/python \
  /path/to/staged/hardware-preflight/probe_mjx_walker.py \
  --output /path/to/fresh-probe-receipt.json
```

No system, shared scientific environment or GPU driver changes are needed.
If inherited `LD_LIBRARY_PATH` overrides the wheel's CUDA libraries, inspect
that compatibility issue and use `env -u LD_LIBRARY_PATH` for this dedicated
probe subprocess; do not mutate persistent shell/service settings.

The assets follow their upstream relative include layout:

```text
assets/xmls/walker.xml
assets/xmls/common/materials.xml
assets/xmls/common/skybox.xml
assets/xmls/common/visual.xml
```

`ASSETS.json` contains raw immutable URLs, hashes and the corresponding official
archive paths. The full archive is unnecessary; the XML uses only builtin
textures, so there are no external meshes or image assets. The probe verifies
all four hashes before MuJoCo parses the XML. It preserves the robot and solver
settings and only sets the .0025 s timestep used by the inspected wrapper.

The frozen hardware experiment is 256 parallel walkers, 64 control holds,
10 physics substeps per .025 s hold, finite forward states, CPU/MJX one-hold
comparison with and without ground contact, and one-state 18x6 action Jacobian.
The Jacobian uses forward AD because the source contact solver contains a
dynamic `lax.while_loop`; reverse AD is not generally supported through it.
No contacts are disabled and no iteration count is changed to obtain gradients.
Finite differences are reported separately rather than treated as a proof
about nondifferentiable contact boundaries.

The JSON receipt is written after each phase, including memory observations
and JIT versus warm timings. An outer timeout/OOM/import/gradient failure is
a compatibility result. Hardware success is not a controller reference, a
terrain task success rate or an Opus/Sol difficulty result. This script was
statically reviewed and syntax-compiled by the child, never GPU-executed.
