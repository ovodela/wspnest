"""Brax-compatible MJX walker prototype with explicit physical/task state."""
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np
from brax.envs.base import Env,State,Wrapper
from brax.envs.wrappers import training as wrappers

from model_builder import Course,make_model

INFO_RESET_KEYS=('elapsed','landings','dwell','physics_trace','substep_goal','substep_landing')


class WalkerCourse(Env):
    def __init__(self,course=Course(),horizon_holds=800,record_evaluations=False):
        self.course=course;self.horizon_holds=horizon_holds
        self.record_evaluations=record_evaluations
        self.mj_model=make_model(course);self.mjx_model=mjx.put_model(self.mj_model)
        self.edges=jp.asarray(course.edges,dtype=jp.float32);self.goal_x=jp.asarray(course.goal_x,dtype=jp.float32)
        self.platform_ids=jp.asarray([self.mj_model.geom(f'platform{i}').id for i in range(4)])
        self.foot_ids=jp.asarray([self.mj_model.geom('right_foot').id,self.mj_model.geom('left_foot').id])
        self.torso_id=self.mj_model.body('torso').id
        if int(self.mj_model.opt.cone)!=int(mujoco.mjtCone.mjCONE_PYRAMIDAL):raise ValueError('Pyramidal source cone required')
        template=mjx.make_data(self.mj_model)
        if np.any(np.asarray(template.contact.dim)!=3):raise ValueError('Decoded source contacts require condim3')
        self._template=template

    @property
    def observation_size(self):return 41

    @property
    def action_size(self):return 6

    @property
    def backend(self):return 'mjx'

    def _obs(self,data,info):
        return jp.concatenate((data.qpos,data.qvel,data.qacc_warmstart,self.edges.ravel(),
            self.goal_x[None],jp.asarray([info['elapsed']/self.horizon_holds]),
            info['landings'].astype(jp.float32),jp.asarray([jp.minimum(info['dwell']/400.,1.)])))

    def reset(self,rng):
        kq,kv=jax.random.split(rng)
        qpos=jp.asarray(self.mj_model.qpos0)+jax.random.uniform(kq,(9,),minval=-.01,maxval=.01)
        qpos=qpos.at[0].add(.02)
        qpos=qpos.at[3:].set(jp.clip(qpos[3:],jp.asarray(self.mj_model.jnt_range[3:,0]),jp.asarray(self.mj_model.jnt_range[3:,1])))
        qvel=jax.random.uniform(kv,(9,),minval=-.02,maxval=.02)
        data=self._template.replace(qpos=qpos,qvel=qvel,qacc_warmstart=jp.zeros(9),ctrl=jp.zeros(6))
        data=mjx.forward(self.mjx_model,data)
        info={'elapsed':jp.zeros(()),'landings':jp.zeros(3,dtype=bool),'dwell':jp.zeros((),dtype=jp.int32),
              'physics_trace':jp.zeros((10,27)),'substep_goal':jp.zeros(10,dtype=bool),
              'substep_landing':jp.zeros((10,3),dtype=bool)}
        metrics={name:jp.zeros(()) for name in ('progress','standing','upright','speed_tracking','terminal',
              'goal_speed','control_cost','physical_fraction','complete_course','height','root_x')}
        return State(data,self._obs(data,info),jp.zeros(()),jp.zeros(()),metrics,info)

    def _top_contacts(self,data):
        contact=data.contact;address=jp.asarray(contact.efc_address)
        # Pyramidal condim3 normal force is sum of all four friction-pyramid coefficients.
        indices=address[:,None]+jp.arange(4)
        valid=(address>=0)&(address+3<data.efc_force.shape[0])
        forces=jp.sum(data.efc_force[jp.clip(indices,0,data.efc_force.shape[0]-1)],axis=1)
        g1,g2=contact.geom1,contact.geom2
        foot1=jp.any(g1[:,None]==self.foot_ids,axis=1);foot2=jp.any(g2[:,None]==self.foot_ids,axis=1)
        normal_z=jp.abs(contact.frame[:,0,2])
        active=valid&(forces>1e-4)&(contact.dist<=0)&(normal_z>=.9)&(jp.abs(contact.pos[:,2])<=.06)
        pair=((g1[:,None]==self.platform_ids)&foot2[:,None])|((g2[:,None]==self.platform_ids)&foot1[:,None])
        inside=(contact.pos[:,0,None]>=self.edges[None,:,0]-1e-4)&(contact.pos[:,0,None]<=self.edges[None,:,1]+1e-4)
        return jp.any(active[:,None]&pair&inside,axis=0)

    def _terminal(self,data,top):
        height=1.3+data.qpos[0];pitch=(data.qpos[2]+jp.pi)%(2*jp.pi)-jp.pi
        return (top[3]&(jp.abs(data.qpos[1]-self.goal_x)<=.35)&(height>1.1)
                &(jp.abs(pitch)<.6)&jp.all(jp.abs(data.qvel)<.5))

    def step(self,state,action):
        action=jp.clip(action,-1.,1.)
        data=state.pipeline_state.replace(ctrl=action)
        info=dict(state.info)
        def integrate(carry,_):
            data,flags,dwell=carry
            # Refresh contact force/geometry at this represented integration node.
            # Inspection uses a temporary forward result. Feeding it into step
            # would warm-start the truncated solver twice and change physics.
            checked=mjx.forward(self.mjx_model,data)
            top=self._top_contacts(checked);landing=top[1:]&(1.3+checked.qpos[0]>1.)
            flags=flags|landing;standing=self._terminal(checked,top)
            dwell=jp.where(standing,dwell+1,0)
            data=mjx.step(self.mjx_model,data)
            trace=jp.concatenate((data.qpos,data.qvel,data.qacc_warmstart))
            return (data,flags,dwell),(trace,standing,landing)
        (data,flags,dwell),(trace,standing,landing)=jax.lax.scan(integrate,
           (data,info['landings'],info['dwell']),None,length=10)
        checked=mjx.forward(self.mjx_model,data)
        top=self._top_contacts(checked);final_stand=self._terminal(checked,top)
        dwell=jp.where(final_stand,dwell,0)
        flags=flags|(top[1:]&(1.3+data.qpos[0]>1.))
        info.update(elapsed=info['elapsed']+1,landings=flags,dwell=dwell,
                    physics_trace=trace,substep_goal=standing,substep_landing=landing)
        height=1.3+data.qpos[0];upright=(1+jp.cos(data.qpos[2]))/2
        stand=jax.nn.sigmoid((height-1.05)/.08)
        distance=self.goal_x-data.qpos[1]
        desired=jp.sign(distance)*jp.minimum(1.,jp.sqrt(2*1.5*jp.maximum(jp.abs(distance)-.1,0.)))
        tracking=jp.exp(-jp.square((data.qvel[1]-desired)/.6))
        progress=(data.qpos[1]-state.pipeline_state.qpos[1])/.025
        terminal=jp.exp(-jp.square(distance/.35))*jp.exp(-jp.sum(data.qvel**2)/.5)*stand*upright
        cost=jp.mean(action**2)
        reward=.025*(2*stand*upright+1.5*tracking*stand*upright+.25*progress+2*terminal-.005*cost-.0001*jp.sum(data.qvel**2))
        invalid=~(jp.all(jp.isfinite(data.qpos))&jp.all(jp.isfinite(data.qvel))&jp.all(jp.isfinite(data.qacc_warmstart)))
        done=(invalid|(height<.6)|(info['elapsed']>=self.horizon_holds)).astype(jp.float32)
        reward=jp.where(invalid,-1.,reward)
        terminal_success=dwell>=400
        fraction=(jp.sum(flags)+terminal_success)/4
        metrics=dict(state.metrics)
        metrics.update({'progress':progress,'standing':stand,'upright':upright,'speed_tracking':tracking,
            'terminal':terminal,'goal_speed':desired,'control_cost':cost,'physical_fraction':fraction,
            'complete_course':(jp.all(flags)&terminal_success).astype(jp.float32),'height':height,'root_x':data.qpos[1]})
        return state.replace(pipeline_state=data,obs=self._obs(data,info),reward=reward,done=done,metrics=metrics,info=info)


class FullAutoReset(Wrapper):
    """Brax autorestart plus explicit reset of observable task-history metadata."""
    def reset(self,rng):
        state=self.env.reset(rng);info=dict(state.info)
        info['first_pipeline_state']=state.pipeline_state;info['first_obs']=state.obs
        info['first_task_info']={key:state.info[key] for key in INFO_RESET_KEYS}
        return state.replace(info=info)

    def step(self,state,action):
        info=dict(state.info)
        if 'steps' in info:info['steps']=jp.where(state.done,0,info['steps'])
        state=state.replace(done=jp.zeros_like(state.done),info=info)
        next_state=self.env.step(state,action)
        def choose(first,current):
            done=next_state.done.reshape(next_state.done.shape+(1,)*(current.ndim-next_state.done.ndim))
            return jp.where(done,first,current)
        pipeline=jax.tree.map(choose,next_state.info['first_pipeline_state'],next_state.pipeline_state)
        obs=choose(next_state.info['first_obs'],next_state.obs);info=dict(next_state.info)
        for key in INFO_RESET_KEYS:info[key]=choose(info['first_task_info'][key],info[key])
        return next_state.replace(pipeline_state=pipeline,obs=obs,info=info)


class RecordBatch(Wrapper):
    def __init__(self,env,collector):super().__init__(env);self.collector=collector

    def step(self,state,action):
        result=self.env.step(state,action)
        payload={'observation':state.obs,'next_observation':result.obs,'action':action,
          'qpos_before':state.pipeline_state.qpos,'qvel_before':state.pipeline_state.qvel,
          'warmstart_before':state.pipeline_state.qacc_warmstart,
          'physics_trace':result.info['physics_trace'],'substep_goal':result.info['substep_goal'],
          'substep_landing':result.info['substep_landing'],'reward':result.reward,'done':result.done,
          'landings':result.info['landings'],'dwell':result.info['dwell'],'metrics':result.metrics}
        jax.debug.callback(self.collector,payload,ordered=True)
        return result


def training_wrapper(collector=None):
    def wrap(env,episode_length,action_repeat=1,randomization_fn=None):
        if randomization_fn is not None:raise ValueError('Prototype uses explicit visible fixed course, no hidden randomization')
        record=env.record_evaluations
        wrapped=wrappers.EpisodeWrapper(env,episode_length,action_repeat)
        wrapped=wrappers.VmapWrapper(wrapped)
        if record:
            if collector is None:raise ValueError('Evaluation recorder required')
            wrapped=RecordBatch(wrapped,collector)
        return FullAutoReset(wrapped)
    return wrap
