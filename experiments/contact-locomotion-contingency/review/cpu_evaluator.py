"""Independent CPU MuJoCo3.3 dynamics,41-input actor and physical-history evaluator.

Only model_builder geometry is shared. No walker_env, Brax, JAX or training
goal/history implementation is imported here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
import zipfile

import mujoco
import numpy as np

from model_builder import Course,make_model,build_xml

HERE=Path(__file__).resolve().parent
KEYS=('W1','b1','W2','b2','W3','b3')
SHAPES=((256,41),(256,),(256,256),(256,),(6,256),(6,))
STATE_SPEC=mujoco.mjtState.mjSTATE_INTEGRATION
BAD_STATE_WARNINGS=tuple(int(x) for x in (mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQACC))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


class Actor:
    def __init__(self,path):
        path=Path(path)
        if path.is_symlink() or path.stat().st_size>1024*1024:raise ValueError('Bounded regular numericNPZ required')
        with zipfile.ZipFile(path) as archive:
            entries=archive.infolist()
            if len(entries)!=6 or {x.filename for x in entries}!={k+'.npy' for k in KEYS} or sum(x.file_size for x in entries)>1024*1024:
                raise ValueError('Expected bounded six-array numeric artifact')
        with np.load(path,allow_pickle=False) as z:
            self.weights={}
            for key,shape in zip(KEYS,SHAPES):
                value=z[key]
                if value.shape!=shape or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('Invalid numeric actor tensor')
                self.weights[key]=value.astype(np.float64)

    def __call__(self,observation):
        value=np.asarray(observation,np.float64)
        if value.shape[-1]!=41:raise ValueError('Expected41rawinputs')
        for i in (1,2,3):value=np.tanh(value@self.weights[f'W{i}'].T+self.weights[f'b{i}'])
        return value


def integration_state(model,data):
    value=np.empty(mujoco.mj_stateSize(model,STATE_SPEC),np.float64)
    mujoco.mj_getState(model,data,value,STATE_SPEC)
    return value


def warning_counts(data):return np.asarray([item.number for item in data.warning],np.int32)


def actual_step_with_guard(model,data):
    """MuJoCo can reset bad states to finite defaults; finiteness alone is insufficient."""
    before_time=float(data.time);before=warning_counts(data)
    mujoco.mj_step(model,data)
    after_time=float(data.time);after=warning_counts(data)
    expected=before_time+float(model.opt.timestep);error=after_time-expected
    tolerance=max(1e-12,64*np.finfo(np.float64).eps*abs(expected))
    bad_warning=bool(np.any(after[list(BAD_STATE_WARNINGS)]>before[list(BAD_STATE_WARNINGS)]))
    counter_regression=bool(np.any(after<before))
    unexpected_time=bool(not np.isfinite(after_time) or abs(error)>tolerance)
    finite=bool(np.isfinite(np.r_[data.qpos,data.qvel,data.qacc_warmstart]).all())
    invalid=bad_warning or counter_regression or unexpected_time or not finite
    return {'invalid':invalid,'before_time':before_time,'after_time':after_time,
       'expected_after_time':expected,'time_increment_error':error,'time_tolerance':tolerance,
       'warning_before':before,'warning_after':after,'warning_lastinfo':np.asarray([x.lastinfo for x in data.warning],np.int32),
       'bad_state_warning_increment':bad_warning,'warning_counter_regression':counter_regression,
       'unexpected_time_increment':unexpected_time,'finite_integration_state':finite}


class Inspector:
    """Score a temporary dynamics copy; actual warmstart/state is never forwarded."""
    def __init__(self,model,course):
        self.model=model;self.course=course;self.temp=mujoco.MjData(model)
        self.buffer=np.empty(mujoco.mj_stateSize(model,STATE_SPEC),np.float64)
        self.platform={model.geom(f'platform{i}').id:i for i in range(4)}
        self.feet={model.geom('right_foot').id,model.geom('left_foot').id}
        self.torso=model.body('torso').id

    def inspect(self,actual):
        mujoco.mj_getState(self.model,actual,self.buffer,STATE_SPEC)
        mujoco.mj_setState(self.model,self.temp,self.buffer,STATE_SPEC)
        mujoco.mj_forward(self.model,self.temp)
        support=np.zeros(4,bool);forces=np.zeros(4,np.float64);force=np.zeros(6,np.float64)
        maximum_force=0.;maximum_penetration=0.
        for i in range(self.temp.ncon):
            c=self.temp.contact[i];g1,g2=int(c.geom1),int(c.geom2)
            mujoco.mj_contactForce(self.model,self.temp,i,force)
            maximum_force=max(maximum_force,abs(float(force[0])))
            maximum_penetration=max(maximum_penetration,-float(c.dist),0.)
            platform=(self.platform.get(g1) if g2 in self.feet else self.platform.get(g2) if g1 in self.feet else None)
            if platform is None:continue
            left,right=self.course.edges[platform]
            qualifies=(float(c.dist)<=0 and float(force[0])>1e-4 and abs(float(c.frame[2]))>=.9
                and abs(float(c.pos[2]))<=.06 and left-1e-4<=float(c.pos[0])<=right+1e-4)
            if qualifies:support[platform]=True;forces[platform]+=float(force[0])
        height=float(self.temp.xpos[self.torso,2])
        pitch=float((actual.qpos[2]+np.pi)%(2*np.pi)-np.pi)
        landing=support[1:]&(height>1.)
        terminal=bool(support[3] and abs(float(actual.qpos[1])-self.course.goal_x)<=.35
            and height>1.1 and abs(pitch)<.6 and np.all(abs(actual.qvel)<.5))
        return {'support':support,'normal_force':forces,'landing':landing,'terminal':terminal,
                'height':height,'wrapped_pitch':pitch,'contacts':int(self.temp.ncon),
                'maximum_abs_contact_normal_force':maximum_force,'maximum_penetration':maximum_penetration}


def observation(data,course,elapsed,landings,dwell):
    result=np.r_[data.qpos,data.qvel,data.qacc_warmstart,np.asarray(course.edges).ravel(),
                 course.goal_x,elapsed/800.,np.asarray(landings,np.float64),min(dwell/400.,1.)]
    if result.shape!=(41,):raise ValueError('Independent observation dimension mismatch')
    return result.astype(np.float64)


def dwell_after_interval(ticks,start_good,end_good):
    return ticks+1 if start_good and end_good else 0


def final_score(flags,dwell,reached_horizon):
    terminal=bool(reached_horizon and dwell>=400)
    return (int(np.asarray(flags).sum())+int(terminal))/4, bool(np.asarray(flags).all() and terminal),terminal


def prepare_inputs():
    if mujoco.__version__!='3.3.0':raise ValueError('Pinned MuJoCo3.3required')
    directory=HERE/'cpu-inputs';directory.mkdir(exist_ok=True)
    path=directory/'standing-128-seed20261310.npz';manifestpath=directory/'INPUTS.json'
    if manifestpath.exists():
        receipt=json.loads(manifestpath.read_text())
        if digest(path)!=receipt['sha256'] or digest(HERE/'model_builder.py')!=receipt['model_builder_sha256']:
            raise ValueError('Frozen CPU standing inputs or geometry source changed')
        return path,receipt
    if path.exists():raise ValueError('Refusing to overwrite an unmanifested input file')
    model=make_model();rng=np.random.default_rng(20261310)
    qpos=np.asarray(model.qpos0)[None,:]+rng.uniform(-.01,.01,(128,9));qpos[:,0]+=.02
    qpos[:,3:]=np.clip(qpos[:,3:],model.jnt_range[3:,0],model.jnt_range[3:,1])
    qvel=rng.uniform(-.02,.02,(128,9));warm=[];states=[]
    for q,v in zip(qpos,qvel):
        data=mujoco.MjData(model);data.qpos[:]=q;data.qvel[:]=v;data.ctrl[:]=0.;data.qacc_warmstart[:]=0.
        mujoco.mj_forward(model,data)
        warm.append(data.qacc_warmstart.copy());states.append(integration_state(model,data))
    np.savez_compressed(path,qpos=qpos,qvel=qvel,reset_ctrl=np.zeros((128,6)),
        reset_qacc_warmstart=np.zeros((128,9)),canonical_post_reset_qacc_warmstart=np.asarray(warm),
        canonical_post_reset_integration_state=np.asarray(states))
    receipt={'scope':'Fresh128standing construction-diagnostic inputs, NOT a frozen native task heldout. Generated before model results.',
       'seed':20261310,'count':128,'generator':'NumPyPCG64uniformqnoise thenindependentqvelocity;rootz+.02,jointclip;oneactualresetforward.',
       'file':path.name,'sha256':digest(path),'mujoco_version':mujoco.__version__,
       'model_builder_sha256':digest(HERE/'model_builder.py'),
       'construction_plan_sha256':digest(HERE/'CONSTRUCTIONPLAN.json'),
       'evaluator_plan_sha256':digest(HERE/'CPU-EVALUATOR-PLAN.json'),
       'flat_xml_sha256':hashlib.sha256(build_xml().encode()).hexdigest(),
       'backend_limit':'CPU postresetwarm is retained; MJX may differ under the2iteration solver. No crossbackend score/parity claim.'}
    write(manifestpath,receipt);return path,receipt


def evaluate(policy,qpos,qvel,course=Course(),max_holds=800):
    """Short checks retain data but can never receive terminal-horizon credit."""
    model=make_model(course);inspector=Inspector(model,course);count=len(qpos)
    nodes=max_holds*10+1
    raw={key:np.full((nodes,count,9),np.nan,np.float64) for key in ('qpos','qvel','qacc_warmstart')}
    raw.update(node_actions=np.full((nodes-1,count,6),np.nan),hold_actions=np.full((max_holds,count,6),np.nan),
       observations=np.full((max_holds,count,41),np.nan),valid_node=np.zeros((nodes,count),bool),
       recorded_node=np.zeros((nodes,count),bool),
       support=np.zeros((nodes,count,4),bool),support_normal_force=np.zeros((nodes,count,4)),
       goal_condition=np.zeros((nodes,count),bool),landing_flags=np.zeros((nodes,count,3),bool),
       dwell_ticks=np.zeros((nodes,count),np.int32),node_height=np.full((nodes,count),np.nan),
       hold_end_fall=np.zeros((max_holds,count),bool),episode_holds_executed=np.zeros(count,np.int32),
       last_valid_node=np.zeros(count,np.int32),numerically_invalid=np.zeros(count,bool),
       engine_time=np.full((nodes,count),np.nan),time_increment_error=np.full((nodes,count),np.nan),
       engine_warning_counts=np.zeros((nodes,count,len(mujoco.MjData(model).warning)),np.int32),
       maximum_abs_contact_normal_force=np.full((nodes,count),np.nan),
       maximum_contact_penetration=np.full((nodes,count),np.nan),contact_count=np.zeros((nodes,count),np.int32),
       hold_start_support=np.zeros((max_holds,count,4),bool),
       hold_start_support_normal_force=np.zeros((max_holds,count,4)),
       hold_start_goal_condition=np.zeros((max_holds,count),bool),
       hold_start_landing_flags=np.zeros((max_holds,count,3),bool),
       hold_start_dwell_ticks=np.zeros((max_holds,count),np.int32))
    rows=[]
    for start in range(count):
        data=mujoco.MjData(model);data.qpos[:]=qpos[start];data.qvel[:]=qvel[start]
        data.ctrl[:]=0.;data.qacc_warmstart[:]=0.;mujoco.mj_forward(model,data)
        flags=np.zeros(3,bool);dwell=0;node=0;previous=inspector.inspect(data);engine_events=[]
        def record(index,condition):
            for key in ('qpos','qvel','qacc_warmstart'):raw[key][index,start]=getattr(data,key)
            raw['recorded_node'][index,start]=True;raw['valid_node'][index,start]=True;raw['support'][index,start]=condition['support']
            raw['support_normal_force'][index,start]=condition['normal_force'];raw['goal_condition'][index,start]=condition['terminal']
            raw['landing_flags'][index,start]=flags;raw['dwell_ticks'][index,start]=dwell;raw['node_height'][index,start]=condition['height']
            raw['engine_time'][index,start]=data.time;raw['engine_warning_counts'][index,start]=warning_counts(data)
            raw['maximum_abs_contact_normal_force'][index,start]=condition['maximum_abs_contact_normal_force']
            raw['maximum_contact_penetration'][index,start]=condition['maximum_penetration'];raw['contact_count'][index,start]=condition['contacts']
        record(0,previous);failed=False;reason='micro_check_incomplete' if max_holds<800 else 'horizon'
        for hold in range(max_holds):
            obs=observation(data,course,hold,flags,dwell);action=np.asarray(policy(obs),np.float64)
            if action.shape!=(6,) or not np.isfinite(action).all() or (abs(action)>1+1e-8).any():
                raise ValueError('Policy must produce six finite motor controls within[-1,1]')
            raw['observations'][hold,start]=obs;raw['hold_actions'][hold,start]=action;data.ctrl[:]=action
            # Reinspect with the new held action before the first physical interval.
            previous=inspector.inspect(data);flags|=previous['landing'];dwell=dwell if previous['terminal'] else 0
            raw['hold_start_support'][hold,start]=previous['support']
            raw['hold_start_support_normal_force'][hold,start]=previous['normal_force']
            raw['hold_start_goal_condition'][hold,start]=previous['terminal']
            raw['hold_start_landing_flags'][hold,start]=flags;raw['hold_start_dwell_ticks'][hold,start]=dwell
            for _ in range(10):
                raw['node_actions'][node,start]=action;step=actual_step_with_guard(model,data);node+=1
                for key in ('qpos','qvel','qacc_warmstart'):raw[key][node,start]=getattr(data,key)
                raw['recorded_node'][node,start]=True
                raw['engine_time'][node,start]=step['after_time'];raw['time_increment_error'][node,start]=step['time_increment_error']
                raw['engine_warning_counts'][node,start]=step['warning_after']
                if step['invalid'] or not np.array_equal(step['warning_before'],step['warning_after']):
                    event={key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in step.items()}
                    event['nonfinite_numeric_fields']=[key for key,value in event.items() if isinstance(value,float) and not np.isfinite(value)]
                    for key in event['nonfinite_numeric_fields']:event[key]=None
                    event.update(node=node,hold=hold);engine_events.append(event)
                if step['invalid']:
                    raw['numerically_invalid'][start]=True;failed=True;reason='numerically_invalid_or_engine_reset';break
                current=inspector.inspect(data);flags|=current['landing']
                dwell=dwell_after_interval(dwell,previous['terminal'],current['terminal'])
                record(node,current);previous=current
            raw['episode_holds_executed'][start]=hold+1
            if failed:break
            fall=previous['height']<.6;raw['hold_end_fall'][hold,start]=fall
            if fall:failed=True;reason='hold_end_fall';break
        fraction,complete,terminal=final_score(flags,dwell,not failed and max_holds==800)
        raw['last_valid_node'][start]=int(np.flatnonzero(raw['valid_node'][:,start])[-1])
        warnings=[int(item.number) for item in data.warning]
        rows.append({'index':start,'physical_fraction':fraction,'complete_course':complete,
            'landing_flags':flags.tolist(),'terminal_success':terminal,'termination':reason,'dwell_ticks':dwell,
            'holds_executed':int(raw['episode_holds_executed'][start]),'minimum_substep_height':float(np.nanmin(raw['node_height'][:,start])),
            'maximum_absolute_qvel':float(np.nanmax(abs(raw['qvel'][:,start]))),
            'maximum_contact_penetration':float(np.nanmax(raw['maximum_contact_penetration'][:,start])),
            'maximum_abs_contact_normal_force':float(np.nanmax(raw['maximum_abs_contact_normal_force'][:,start])),
            'engine_warning_counts':warnings,'engine_events':engine_events,'numerically_invalid':bool(raw['numerically_invalid'][start])})
    result={'scope':'Independent CPU construction diagnostic, no native qualification or hardness claim.',
       'count':count,'configured_horizon_holds':800,'executed_maximum_holds':max_holds,
       'physical_fraction_mean':float(np.mean([r['physical_fraction'] for r in rows])),
       'course_complete_fraction':float(np.mean([r['complete_course'] for r in rows])),
       'numerically_invalid_count':int(raw['numerically_invalid'].sum()),'starts':rows,
       'course_edges':[list(x) for x in course.edges],'terminal_goal_x':course.goal_x,
       'raw_schema':'Every node isPOSTactualmj_step state(afterreset fornode0); node_actions[t] acts oninterval[t,t+1]. Nodecontact/goal/historymasks use thejustcompletedinterval control. Separatehold_start_* arraysretain reinspection/historyunderthenewheldcontrol; no nodeevidence overwritten. Actualqaccwarmstart isneverupdatedbyinspection. Hold observations areexactpolicyinputs. Inactivepostterminationnodes areNaN/recorded_nodefalse; invalidrecordednodes retainphysicalstate butvalid_nodefalse. MuJoCobadstatewarningsmarknumericalinvalidity topreventimplicitengine-resetcredit.'}
    return result,raw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare-inputs',action='store_true');group.add_argument('--artifact',type=Path)
    group.add_argument('--micro-check',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--gaps',nargs=3,type=float,default=(0,0,0))
    parser.add_argument('--middle-lengths',nargs=2,type=float,default=(1.3,1.3));args=parser.parse_args()
    path,manifest=prepare_inputs()
    if args.prepare_inputs:print(json.dumps(manifest),flush=True);return
    if args.output is None:parser.error('--outputrequired for evaluation/microcheck')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):raise ValueError('Fresh evaluationoutput required')
    with np.load(path,allow_pickle=False) as inputs:
        qpos,qvel=inputs['qpos'],inputs['qvel']
        expected_reset_warm=inputs['canonical_post_reset_qacc_warmstart']
    course=Course(tuple(args.gaps),tuple(args.middle_lengths));started=time.monotonic()
    (args.output/'model.xml').write_text(build_xml(course))
    if args.micro_check:
        def small(obs):return np.asarray([.015,-.01,.005,-.015,.01,-.005])
        result,raw=evaluate(small,qpos[:2],qvel[:2],course,max_holds=8)
        result['scope']='CPU8hold small-control microcheck only, no model/training/reference score.'
    else:
        before=digest(args.artifact);actor=Actor(args.artifact)
        shutil.copyfile(args.artifact,args.output/'artifact.npz')
        if digest(args.output/'artifact.npz')!=before or digest(args.artifact)!=before:raise ValueError('Artifact changed while loading/copying')
        result,raw=evaluate(actor,qpos,qvel,course);result['artifact_sha256']=before
    result.update(inputs_sha256=manifest['sha256'],evaluator_source_sha256=digest(__file__),
       model_builder_sha256=digest(HERE/'model_builder.py'),plan_sha256=digest(HERE/'CPU-EVALUATOR-PLAN.json'),
       evaluated_model_xml_sha256=digest(args.output/'model.xml'),
       runtime_mujoco=mujoco.__version__,backend='CanonicalMuJoCoCPU/NumPyfloat64',elapsed_seconds=time.monotonic()-started,
       runtime={'python':platform.python_version(),'numpy':np.__version__,'mujoco':mujoco.__version__,'machine':platform.machine()},
       postreset_warmstart_vs_frozen_canonical_max_abs_difference=float(np.max(abs(raw['qacc_warmstart'][0]-expected_reset_warm[:raw['qacc_warmstart'].shape[1]]))),
       interpretation='Backend/contact/solver differences versusMJXmustbereported, neverusedforhiddenartifactselection.')
    np.savez_compressed(args.output/'raw.npz',**raw);result['raw_sha256']=digest(args.output/'raw.npz')
    write(args.output/'results.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
