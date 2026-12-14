"""Root-run flat positive-control PPO pilot using the unmodified Brax0.12.1 API."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import time
import traceback

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.75')
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION','highest')

import jax
import jax.numpy as jp
import numpy as np
from flax import serialization
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from context_env import CourseBank,ContextWalkerCourse,proposed_training_bank
from model_builder import Course,build_xml
from numeric_actor import NumericActor,export_mean
from walker_env import training_wrapper

HERE=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def masked_normalize(obs,normalizer):
    mean=normalizer.mean.at[27:].set(0.)
    std=jp.maximum(normalizer.std,.1).at[27:].set(1.)
    return (obs-mean)/std


def network_factory(observation_size,action_size,preprocess_observations_fn=None):
    del preprocess_observations_fn
    return ppo_networks.make_ppo_networks(observation_size,action_size,
       preprocess_observations_fn=masked_normalize,policy_hidden_layer_sizes=(256,256),
       value_hidden_layer_sizes=(256,256),activation=jax.nn.tanh)


class Budget:
    def __init__(self,output,settings):self.output=output;self.settings=settings
    def check(self):
        used=sum(p.stat().st_size for p in self.output.rglob('*') if p.is_file())
        free=shutil.disk_usage(self.output).free
        if used>self.settings['disk_budget_bytes'] or free<self.settings['free_disk_floor_bytes']:
            raise RuntimeError('Fixed prototype disk budget/free-space floor reached')


class EvaluationRecorder:
    """Record every stock evaluation transition, then score its first episode."""
    def __init__(self,output,budget,horizon):
        self.output=output;self.budget=budget;self.horizon=horizon;self.events=[];self.summaries=[]

    def collect(self,payload):
        def flatten(value,prefix=''):
            out={}
            for key,item in value.items():
                name=prefix+key
                if isinstance(item,dict):out.update(flatten(item,name+'__'))
                else:out[name]=np.asarray(item).copy()
            return out
        self.events.append(flatten(payload))

    def flush(self,step):
        jax.effects_barrier()
        if not self.events:return None
        events=self.events;self.events=[]
        arrays={key:np.stack([row[key] for row in events]) for key in events[0]}
        done=arrays['done'].astype(bool);n=done.shape[1]
        first=np.where(done.any(0),done.argmax(0),len(done)-1)
        flags=arrays['landings'][first,np.arange(n)]
        dwell=arrays['dwell'][first,np.arange(n)]
        elapsed=arrays['next_observation'][first,np.arange(n),36]*self.horizon
        # No credit from autoreset episodes and no early terminal-success latch.
        terminal=(dwell>=400)&(elapsed>=self.horizon-.5)
        points=(flags.sum(1)+terminal)/4
        complete=flags.all(1)&terminal
        arrays.update(first_episode_last_transition=first,first_episode_landing_flags=flags,
                      first_episode_terminal_success=terminal,first_episode_physical_fraction=points,
                      first_episode_complete_course=complete)
        directory=self.output/f'evaluation-{step:010d}';directory.mkdir(exist_ok=False)
        np.savez_compressed(directory/'trajectory.npz',**arrays)
        result={'callback_step':int(step),'count':n,'physical_fraction_mean':float(points.mean()),
            'course_complete_fraction':float(complete.mean()),'physical_fractions':points.tolist(),
            'course_complete':complete.tolist(),'first_episode_last_transition':first.tolist(),
            'terminal_success':terminal.tolist(),'landing_flags':flags.tolist(),
            'raw_sha256':digest(directory/'trajectory.npz'),
            'schema':'hold observations/actions/reward/done;physics_trace is10 POSTintegration states(qpos,qvel,qaccwarmstart);substep_goal/landing are corresponding PREintegration node conditions, plus finalnode reflected in nextobs/landings/dwell. All first-episode and later stock-autoreset transitions retained; only first episode scored.'}
        write(directory/'physical-results.json',result);self.summaries.append(result);self.budget.check()
        return result


def unpack_callback(params):
    if len(params)==3:return params
    if len(params)==2 and hasattr(params[1],'policy'):
        return params[0],params[1].policy,params[1].value
    raise ValueError('Unexpected pinned Brax callback parameter structure')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=HERE/'TRAINPLAN-flat.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--review-only',action='store_true',help='CPU reset/one-hold/network/export checks; no optimization')
    args=parser.parse_args();settings=json.loads(args.plan.read_text())
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):raise ValueError('Fresh output directory required')
    versions={name:importlib.metadata.version(name) for name in settings['packages']}
    if versions!=settings['packages']:raise ValueError('Pinned runtime versions changed')
    if not args.review_only and jax.default_backend()!='gpu':raise ValueError('Root training requires actual GPU; no implicit CPU fallback')
    budget=Budget(output,settings);budget.check();started=time.monotonic()
    sourcehashes={p.relative_to(HERE).as_posix():digest(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and (p.suffix=='.py' or p.parent==HERE/'assets' or p.parent==HERE/'assets/common')}
    # Avoid recursive output inventory if root elects to place a run inside prototype.
    sourcehashes={k:v for k,v in sourcehashes.items() if not (HERE/k).is_relative_to(output)}
    write(output/'inputs.json',{'plan':settings,'plan_sha256':digest(args.plan),
      'run_scope':settings['scope'],'smoke_only':settings.get('smoke_only',False),
      'construction_plan_sha256':digest(HERE/'../prototype/CONSTRUCTIONPLAN.json'),'source_sha256':sourcehashes,
      'brax_installed_train_sha256':digest(inspect.getsourcefile(ppo.train)),
      'runtime_versions':versions,'devices':[str(d) for d in jax.devices()],
      'initial_root_prng':np.asarray(jax.random.PRNGKey(settings['seed'])).tolist(),
      'optimizer_and_evolving_training_prng_retained':False,'exact_resume_supported':False,
      'all_training_states_retained':False,'training_retention':'RAM buffers plus seed,actual callback counts and stock aggregate training metrics only.'})
    bank=proposed_training_bank(settings['course_bank_size'], settings['course_bank_seed'])
    bank.save(output/'course-bank.npz')
    write(output/'course-bank.json', {'count':len(bank), 'seed':settings['course_bank_seed'], 'parameters_sha256':digest(output/'course-bank.npz'), 'scope':'Frozen contextual training bank; no heldout inputs.'})
    env=ContextWalkerCourse(bank,horizon_holds=settings['episode_length'])
    evalenv=ContextWalkerCourse(bank,horizon_holds=settings['episode_length'],record_evaluations=True)
    (output/'model.xml').write_text(build_xml(Course()))
    recorder=EvaluationRecorder(output,budget,settings['episode_length'])
    network=network_factory(41,6)
    globalkey,_=jax.random.split(jax.random.PRNGKey(settings['seed']))
    keypolicy,keyvalue=jax.random.split(globalkey)
    policy,value=network.policy_network.init(keypolicy),network.value_network.init(keyvalue)
    normalizer=running_statistics.init_state(jax.ShapeDtypeStruct((41,),jp.float32))
    check_state=jax.jit(env.reset)(jax.random.PRNGKey(settings['seed']+1));check_state.obs.block_until_ready()
    observations=np.asarray(check_state.obs)[None,:]
    parity_records=[]
    def checkpoint(step,normalizer,policy,value):
        directory=output/f'checkpoint-{step:010d}';directory.mkdir(exist_ok=False)
        (directory/'policy-value-normalizer.msgpack').write_bytes(serialization.to_bytes(
            {'normalizer':normalizer,'policy':policy,'value':value}))
        export_mean(directory/'weights.npz',normalizer,policy)
        logits=np.asarray(network.policy_network.apply(normalizer,policy,jp.asarray(observations)))
        error=float(np.max(abs(NumericActor(directory/'weights.npz')(observations)-np.tanh(logits[:,:6]))))
        record={'step':int(step),'weights_sha256':digest(directory/'weights.npz'),
          'policy_value_normalizer_sha256':digest(directory/'policy-value-normalizer.msgpack'),
          'export_forward_max_abs_action_error':error,'optimizer_and_evolving_training_prng_retained':False,
          'exact_resume_supported':False,'source_manifest_sha256':digest(output/'inputs.json')}
        write(directory/'receipt.json',record);parity_records.append(record);budget.check()
        return directory
    checkpoint(0,normalizer,policy,value)
    if args.review_only:
        state=jax.jit(env.step)(check_state,jp.zeros(6));state.obs.block_until_ready()
        write(output/'results.json',{'status':'cpu_review_no_training','observation_shape':list(state.obs.shape),
          'finite_observation':bool(np.isfinite(np.asarray(state.obs)).all()),'zero_action_hold_reward':float(state.reward),
          'initial_export_parity':parity_records[-1],'elapsed_seconds':time.monotonic()-started,
          'task_reference_validated':False,'hardness_measured':False})
        return
    def progress(step,metrics):
        physical=recorder.flush(step)
        entry={'step':int(step),'elapsed_seconds':time.monotonic()-started,
          'stock_brax_metrics':{key:np.asarray(value).tolist() for key,value in metrics.items()},
          'retained_first_episode_physical_results':physical,
          'warning':'Stock eval/episode_physical_fraction is sum of prefix metrics, not final physical score.'}
        with (output/'progress.jsonl').open('a') as stream:stream.write(json.dumps(entry)+'\n')
        print(json.dumps(entry),flush=True)
        budget.check()
    def policy_callback(step,make_policy,params):
        del make_policy
        checkpoint(int(step),*unpack_callback(params))
    def timeout_handler(signum,frame):raise TimeoutError('Fixed flat pilot wall cap reached')
    signal.signal(signal.SIGALRM,timeout_handler)
    signal.setitimer(signal.ITIMER_REAL,max(.001,settings['wall_seconds']-(time.monotonic()-started)))
    try:
        make_policy,params,metrics=ppo.train(environment=env,eval_env=evalenv,
          wrap_env_fn=training_wrapper(recorder.collect),
          network_factory=network_factory,progress_fn=progress,policy_params_fn=policy_callback,
          deterministic_eval=True,normalize_observations=True,num_resets_per_eval=1,
          restore_checkpoint_path=settings.get('restore_checkpoint_path'),
          **{key:settings[key] for key in ('num_timesteps','episode_length','num_envs','num_eval_envs',
             'unroll_length','batch_size','num_minibatches','num_updates_per_batch','num_evals',
             'learning_rate','discounting','gae_lambda','entropy_cost','clipping_epsilon','seed')})
        del make_policy,metrics
        signal.setitimer(signal.ITIMER_REAL,0)
        if time.monotonic()-started>settings['wall_seconds']:
            raise TimeoutError('Wall cap expired before final export')
        normalizer,policy,value=params
        export_mean(output/'weights.npz',normalizer,policy)
        if time.monotonic()-started>settings['wall_seconds']:
            raise TimeoutError('Final export exceeded wall cap; retained only as incomplete')
        steps=parity_records[-1]['step']
        write(output/'results.json',{'status':'completed_fixed_flat_pilot','requested_transitions':settings['num_timesteps'],
          'run_scope':settings['scope'],'smoke_only':settings.get('smoke_only',False),
          'actual_callback_transitions':steps,'elapsed_seconds':time.monotonic()-started,
          'weights_sha256':digest(output/'weights.npz'),'fixed_final_only':True,
          'evaluations':recorder.summaries,'checkpoint_receipts':parity_records,
          'optimizer_and_evolving_training_prng_retained':False,'all_training_states_retained':False,
          'reference_validated':False,'hardness_measured':False,
          'interpretation':'Flat construction only. Physical fraction is4raw subgoals; stock prefix-metric sums are not readiness scores. Independent CPU contact validation and new frozen gap cohorts still required.'})
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL,0)
        write(output/'failure.json',{'status':'timeout' if isinstance(error,TimeoutError) else 'failed',
          'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),
          'elapsed_seconds':time.monotonic()-started,'retained_checkpoint_receipts':parity_records,
          'completed_fixed_training':False,'reference_validated':False,'hardness_measured':False})
        raise


if __name__=='__main__':main()
