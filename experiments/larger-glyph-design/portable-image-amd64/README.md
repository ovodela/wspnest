# Larger-glyph portable Linux amd64 research runtime

Build and public-only numerical validation completed on 2026-12-11. This is a
separate amd64 recipe; the completed arm64 recipe and its receipts are unchanged.

- Tag: `wspnest-larger-glyph-portable-amd64:20261211-v1`
- Image ID: `sha256:9e840fdde687c5a9e24f8385fc55c09f6ad37b1984116537bae7b7760c6c52a4`
- Docker-reported size: 1,004,842,017 bytes; architecture: `linux/amd64`.
- Runtime: Python 3.12.16, Node 22.16.0, npm 9.2.0, Claude Code 2.1.337,
  Codex CLI 0.175.0, NumPy 2.4.6, SciPy 1.18.1, Torch 2.15.0+cpu.
- Exact architecture-specific Python and Node base manifest digests are pinned
  in `Dockerfile`; Python runtime dependencies are pinned in `requirements.txt`.

The upstream glyph work is credited to Eshaan Agarwal (MIT), WSPNest PR 24,
commit `86a38c4eda4e5c340ab88222e4bc2eb0abb7b92d`.

## Validation evidence

`protocol.json` declares inputs and tolerances before the build/comparison.
The build succeeded without dependency-version substitutions. Fresh validation
containers had no network, at most 2 GiB RAM, 2 CPUs, and 128 processes.

`amd64-public-validation.json` verifies the public forward utility and compares
its synthetic logits against an independent Torch implementation; maximum error
was `3.725290298461914e-08`.

`amd64-public-comparison.json` compares the same synthetic inputs and 64 public
calibration images for each of four public checkpoints against the completed
arm64 portable image. All logits passed the predeclared `rtol=1e-5, atol=1e-4`;
all argmax predictions matched. Floating-point logits were not byte-identical.
Maximum absolute error across public checkpoints was `9.5367431640625e-06`.
The public logit arrays are saved under `comparison-output/`.

`source-preservation.json` verifies all 21 snapshotted arm64 files remained
unchanged and all eight preregistered amd64 input hashes remained unchanged.
The isolated amd64 builder was stopped after validation (`builder-stop.log`).
The image and build cache remain available; no active images were retagged.

## Reproduce the build

Run from this directory, with Docker available. The builder name below is
separate from the existing default builder; do not pass `--use`.

```sh
docker buildx create --name wspnest-portable-amd64-isolated-20261211 \
  --driver docker-container --driver-opt memory=2g,cpu-quota=200000,cpu-period=100000
# If the named builder already exists, omit create.
docker buildx build --builder wspnest-portable-amd64-isolated-20261211 \
  --platform linux/amd64 --load --progress plain \
  -t wspnest-larger-glyph-portable-amd64:20261211-v1 -f Dockerfile .
```

For a new local repeat, prefer a new tag to preserve this receipt's image.
Registry content, package availability, and unpinned transitive components can
still affect rebuilding; this is not a fully hermetic image.

## Reproduce the checks

From this directory, set `PUBLIC_BUNDLE` to the public calibration bundle
containing `case-00` through `case-03`. No hidden task files are needed.

```sh
PUBLIC_BUNDLE=/absolute/path/to/larger-glyph-public-screen/public
PORTABLE_DIR="$PWD"
mkdir -p comparison-output
docker run --rm --network none --platform linux/amd64 --memory 2g --cpus 2 \
  --pids-limit 128 wspnest-larger-glyph-portable-amd64:20261211-v1 \
  python3 /opt/portable/inspect_versions.py
docker run --rm --network none --platform linux/amd64 --memory 2g --cpus 2 \
  --pids-limit 128 wspnest-larger-glyph-portable-amd64:20261211-v1 \
  python3 /opt/portable/validate_public_model.py

docker run --rm --network none --platform linux/arm64 --memory 2g --cpus 2 \
  --pids-limit 128 \
  --mount "type=bind,src=$PUBLIC_BUNDLE,dst=/opt/public,readonly" \
  --mount "type=bind,src=$PORTABLE_DIR/compare_public.py,dst=/opt/portable/compare_public.py,readonly" \
  --mount "type=bind,src=$PORTABLE_DIR/comparison-output,dst=/opt/output" \
  wspnest-larger-glyph-portable:20261211-v1 \
  python3 /opt/portable/compare_public.py --out /opt/output/arm64-logits.npz

docker run --rm --network none --platform linux/amd64 --memory 2g --cpus 2 \
  --pids-limit 128 \
  --mount "type=bind,src=$PUBLIC_BUNDLE,dst=/opt/public,readonly" \
  --mount "type=bind,src=$PORTABLE_DIR/compare_public.py,dst=/opt/portable/compare_public.py,readonly" \
  --mount "type=bind,src=$PORTABLE_DIR/comparison-output,dst=/opt/output" \
  wspnest-larger-glyph-portable-amd64:20261211-v1 \
  python3 /opt/portable/compare_public.py --out /opt/output/amd64-logits.npz \
  --reference /opt/output/arm64-logits.npz

docker buildx stop wspnest-portable-amd64-isolated-20261211
```

Use a fresh output directory to retain the original saved comparison arrays.

## Limits

- The amd64 checks ran under Docker emulation on an arm64 host. They do not
  establish native GCP throughput or resource requirements for agent evaluation.
- Validation covers runtime versions and public forward computations, not
  Harbor execution, hidden grading, training parity, or agent/model evaluation.
- This image is not a byte-identical or full-filesystem clone of the active
  native runtime. As with the arm64 portable recipe, it omits the unused
  mini-swe uv environment; system `git` and `curl` are absent.
- Direct apt package versions are pinned, but transitive apt snapshots and npm
  transitive integrity are not completely locked. Base manifest digests differ
  by architecture, and binary wheels differ accordingly.
- No credentials, model API calls, private targets, or task-generator edits
  were used in these checks. `compare_public.py` was mounted read-only rather
  than baked into the image.
