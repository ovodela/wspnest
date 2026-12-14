"""Root-owned bounded MJX hardware probe; no training or Playground import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

# Set before importing JAX. Device allocation remains demand driven.
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.75')
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION', 'highest')
os.environ.setdefault('JAX_PLATFORMS', 'cuda')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--holds', type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output receipt required')
    here = Path(__file__).resolve().parent
    plan = json.loads((here/'PLAN.json').read_text())
    manifest = json.loads((here/'ASSETS.json').read_text())
    if args.batch != plan['batch'] or args.holds != plan['throughput_holds']:
        raise ValueError('Probe dimensions differ from frozen plan')
    for row in manifest['files']:
        path = here/row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Asset hash mismatch')
    result = dict(scope=plan['scope'], plan_sha256=hashlib.sha256((here/'PLAN.json').read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  asset_manifest_sha256=hashlib.sha256((here/'ASSETS.json').read_bytes()).hexdigest(),
                  events=[], status='running')
    started = time.monotonic()
    def record(phase, **values):
        result['events'].append(dict(phase=phase, seconds=time.monotonic()-started, **values))
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result['events'][-1]), flush=True)
    def gpu_memory():
        p = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,memory.free',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        return p.stdout.strip()
    try:
        import importlib.metadata
        import jax
        import jax.numpy as jp
        import mujoco
        from mujoco import mjx
        import numpy as np
        versions = {name:importlib.metadata.version(name) for name in
                    ['jax', 'jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'mujoco', 'mujoco-mjx', 'numpy', 'scipy']}
        if any(versions[k] != v for k, v in plan['packages'].items()):
            raise ValueError('Runtime package version differs from frozen plan')
        if jax.default_backend() != 'gpu':
            raise RuntimeError('CUDA backend required; CPU fallback is not a pass')
        device = jax.devices()[0]
        record('device', versions=versions, devices=[str(d) for d in jax.devices()], memory=gpu_memory())
        model = mujoco.MjModel.from_xml_path(str(here/'assets/xmls/walker.xml'))
        model.opt.timestep = .0025  # Exact timestep used by the inspected wrapper.
        if (model.nq, model.nv, model.nu) != (9, 9, 6):
            raise ValueError('Unexpected source robot dimensions')
        mjmodel = mjx.put_model(model)
        def one_hold(data, action):
            data = data.replace(ctrl=action)
            return jax.lax.fori_loop(0, 10, lambda _, d:mjx.step(mjmodel, d), data)
        hold_jit = jax.jit(one_hold)
        action = np.array([.08, -.06, .04, -.08, .06, -.04], dtype=np.float32)
        def initial(offset):
            data = mujoco.MjData(model)
            data.qpos[:] = model.qpos0
            data.qpos[0] += offset  # Source first root coordinate is vertical translation.
            data.ctrl[:] = action
            mujoco.mj_forward(model, data)
            return data
        parity = []
        for label, offset in [('clearance', .04), ('contact', -.005)]:
            cpu = initial(offset)
            before = mjx.put_data(model, cpu)
            t0 = time.monotonic()
            gpu = hold_jit(before, jp.asarray(action))
            gpu.qpos.block_until_ready()
            compile_and_hold = time.monotonic()-t0
            for _ in range(10):
                mujoco.mj_step(model, cpu)
            qerr = float(np.max(np.abs(np.asarray(gpu.qpos)-cpu.qpos)))
            verr = float(np.max(np.abs(np.asarray(gpu.qvel)-cpu.qvel)))
            if not (np.isfinite(np.asarray(gpu.qpos)).all() and np.isfinite(np.asarray(gpu.qvel)).all()):
                raise FloatingPointError('Nonfinite one-hold dynamics')
            parity.append(dict(case=label, qpos_max_error=qerr, qvel_max_error=verr,
                               cpu_contacts=int(cpu.ncon), compile_and_hold_seconds=compile_and_hold))
        record('one_hold_parity', cases=parity, memory=gpu_memory(),
               note='Measured CPU/MJX discrepancies, not yet a contact-rich task parity certificate.')
        base = mjx.put_data(model, initial(0.))
        # Broadcast the same valid dynamic state; no random policy is trained.
        batch = jax.tree.map(lambda x:jp.broadcast_to(x, (args.batch,)+x.shape), base)
        rng = np.random.default_rng(20261280)
        controls = jp.asarray(rng.uniform(-.15, .15, (args.batch, model.nu)).astype(np.float32))
        def roll(data, actions):
            def body(d, _):
                return jax.vmap(one_hold)(d, actions), None
            return jax.lax.scan(body, data, None, length=args.holds)[0]
        roll_jit = jax.jit(roll)
        t0 = time.monotonic(); final = roll_jit(batch, controls); final.qpos.block_until_ready()
        first_seconds = time.monotonic()-t0
        if not (np.isfinite(np.asarray(final.qpos)).all() and np.isfinite(np.asarray(final.qvel)).all()):
            raise FloatingPointError('Nonfinite batch rollout')
        t0 = time.monotonic(); final = roll_jit(batch, controls); final.qpos.block_until_ready()
        warm_seconds = time.monotonic()-t0
        record('batch_rollout', batch=args.batch, holds=args.holds, integration_steps=args.holds*10,
               compile_and_rollout_seconds=first_seconds, warm_rollout_seconds=warm_seconds,
               physical_steps_per_second=args.batch*args.holds*10/warm_seconds,
               control_holds_per_second=args.batch*args.holds/warm_seconds,
               finite=True, memory=gpu_memory(), device_memory_stats=device.memory_stats())
        # Dynamic contact solver while_loop does not in general support reverse AD.
        # Forward AD differentiates the actual fixed source solver; do not remove contacts.
        def endpoint(u):
            data = one_hold(base, u)
            return jp.concatenate((data.qpos, data.qvel))
        jacobian = jax.jit(jax.jacfwd(endpoint))
        t0 = time.monotonic(); jac = jacobian(jp.asarray(action)); jac.block_until_ready()
        jac_np = np.asarray(jac)
        if not np.isfinite(jac_np).all() or np.linalg.norm(jac_np) <= 0:
            raise FloatingPointError('Action Jacobian is nonfinite or identically zero')
        endpoint_jit = jax.jit(endpoint)
        eps = .001
        fd = []
        for i in range(6):
            perturb = np.zeros(6, dtype=np.float32); perturb[i] = eps
            fd.append((np.asarray(endpoint_jit(jp.asarray(action+perturb)))
                       -np.asarray(endpoint_jit(jp.asarray(action-perturb))))/(2*eps))
        fd = np.column_stack(fd)
        record('action_gradient', shape=list(jac_np.shape), finite=True,
               norm=float(np.linalg.norm(jac_np)), compile_and_gradient_seconds=time.monotonic()-t0,
               finite_difference_eps=eps, finite_difference_max_error=float(np.max(np.abs(jac_np-fd))),
               finite_difference_relative_l2=float(np.linalg.norm(jac_np-fd)/max(np.linalg.norm(jac_np), 1e-12)),
               mode='forward AD through exact contact solver', memory=gpu_memory(),
               device_memory_stats=device.memory_stats())
        result['status'] = 'hardware_forward_and_gradient_pass'
        result['task_reference_validated'] = False
        result['hardness_measured'] = False
        record('complete', elapsed_seconds=time.monotonic()-started)
    except Exception as error:
        result['status'] = 'failed'
        record('failure', exception_type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
