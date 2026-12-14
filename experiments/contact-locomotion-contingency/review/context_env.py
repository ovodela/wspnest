"""Separate visible-course training prototype; the active baseline is untouched.

Only pure MJX3.3 box/capsule physics is supported. A numeric geometry packet
comes from a fresh CPU Course model. Three dynamic fields are replaced; two
unused static metadata fields deliberately stay at their base values. See the
prospective PLAN and FIELD-PHYSICS-PROOF before treating this as any reference.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
import hashlib
import importlib.metadata
from pathlib import Path
import sys

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

HERE = Path(__file__).resolve().parent
PROTOTYPE = HERE
sys.path.insert(0, str(PROTOTYPE))
from model_builder import Course, make_model
from walker_env import WalkerCourse

BUILDER_SHA = '1c5fa948f0b1594361e2a9bd47fd0a418b156384f39e2d606b94cd005512df7a'
BASE_ENV_SHA = 'd3f91b8cf24ec69ac02bc95ed6db53de7a43d8a093b17ca39bb158e131394554'


def check_dependencies():
    if jax.config.jax_enable_x64:
        raise ValueError('Reviewed geometry packets require default float32 MJX')
    for package, expected in [('mujoco', '3.3.0'), ('mujoco-mjx', '3.3.0'), ('jax', '0.5.3')]:
        if importlib.metadata.version(package) != expected:
            raise ValueError('Unreviewed context geometry backend')
    for name, expected in [('model_builder.py', BUILDER_SHA), ('walker_env.py', BASE_ENV_SHA)]:
        if hashlib.sha256((PROTOTYPE/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Context prototype needs review against changed baseline')


@dataclass(frozen=True)
class CourseBank:
    parameters: np.ndarray
    geom_pos: jax.Array
    geom_size: jax.Array
    geom_rbound: jax.Array
    edges: jax.Array
    goal_x: jax.Array

    def __len__(self):
        return len(self.parameters)

    @classmethod
    def from_courses(cls, courses):
        """Host construction only; not called from jit or an optimizer.

        Fresh CPU-derived float32 fields avoid a different float32 cumulative
        sum changing the intended course. No full MJX model per course is kept.
        The bank is an environment/world dataset, never a submitted policy.
        """
        check_dependencies()
        courses = tuple(courses)
        if not courses:
            raise ValueError('At least one explicit course required')
        parameters, positions, sizes, bounds, edges, goals = [], [], [], [], [], []
        for course in courses:
            values = np.asarray((*course.gaps, *course.middle_lengths), dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError('Finite visible geometry required')
            m = make_model(course)
            if (m.nq, m.nv, m.nu, m.ngeom, m.nnumeric, m.nhfield) != (9, 9, 6, 11, 0, 0):
                raise ValueError('Unexpected context topology or contact allocation cap')
            parameters.append(values)
            positions.append(m.geom_pos.astype(np.float32))
            sizes.append(m.geom_size.astype(np.float32))
            bounds.append(m.geom_rbound.astype(np.float32))
            edges.append(np.asarray(course.edges, dtype=np.float32))
            goals.append(np.float32(course.goal_x))
        return cls(np.stack(parameters), jp.asarray(np.stack(positions)),
                   jp.asarray(np.stack(sizes)), jp.asarray(np.stack(bounds)),
                   jp.asarray(np.stack(edges)), jp.asarray(np.stack(goals)))

    def course_for(self, index):
        """Host-only reconstruction for independent CPU evaluation/rendering."""
        row = self.parameters[int(index)]
        return Course(tuple(row[:3]), tuple(row[3:]))

    def cpu_model_for(self, index):
        return make_model(self.course_for(index))

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError('Refusing to replace a frozen geometry bank')
        np.savez_compressed(path, parameters=self.parameters, geom_pos=np.asarray(self.geom_pos),
                            geom_size=np.asarray(self.geom_size), geom_rbound=np.asarray(self.geom_rbound),
                            edges=np.asarray(self.edges), goal_x=np.asarray(self.goal_x))


class ContextWalkerCourse(WalkerCourse):
    """One41-input policy, fully visible geometry, course fixed per episode.

    Uses shallow local binding rather than mutating self while tracing. This is
    the functional equivalent of the official Playground model/in_axes wrapper.
    Baseline model/reward/scoring source stays unchanged. Outside step/reset,
    mj_model/mjx_model describe the base template; use cpu_model_for(course_id)
    to reconstruct a selected world's full CPU metadata.
    """
    def __init__(self, bank, horizon_holds=800, record_evaluations=False):
        check_dependencies()
        if not isinstance(bank, CourseBank) or len(bank) < 1:
            raise ValueError('Explicit numeric course bank required')
        super().__init__(Course(), horizon_holds, record_evaluations)
        if self._template.contact.dist.shape[0] != 56:
            raise ValueError('All56potential contacts must remain allocated')
        self.bank = bank
        self._context_base_model = self.mjx_model

    def model_for(self, index):
        # geom_aabb/rbound_hfield remain static. They are unused by this exact
        # backend's box/capsule dynamics, not generally safe for Warp/hfields.
        return self._context_base_model.replace(geom_pos=self.bank.geom_pos[index],
            geom_size=self.bank.geom_size[index], geom_rbound=self.bank.geom_rbound[index])

    def _bound(self, index):
        bound = copy.copy(self)
        bound.mjx_model = self.model_for(index)
        bound.edges = self.bank.edges[index]
        bound.goal_x = self.bank.goal_x[index]
        return bound

    def reset_for(self, index, rng):
        """Explicit index is for audits; normal resets sample uniformly."""
        bound = self._bound(index)
        state = WalkerCourse.reset(bound, rng)
        info = dict(state.info)
        info['course_index'] = jp.asarray(index, dtype=jp.int32)
        info['course_edges'] = bound.edges
        info['course_goal_x'] = bound.goal_x
        return state.replace(info=info)

    def reset(self, rng):
        choice_key, state_key = jax.random.split(rng)
        index = jax.random.randint(choice_key, (), 0, len(self.bank))
        return self.reset_for(index, state_key)

    def step(self, state, action):
        # Trusted reset chose the index, and all consequences are in the visible
        # edges/goal. Duplicate indices with equal geometry are physically equal.
        return WalkerCourse.step(self._bound(state.info['course_index']), state, action)


def proposed_training_bank(count=1024, seed=20261330):
    """Explicit root-owned future constructor, NOT run by child or on import.

    This finite bank is only a baseline sampling choice. Fresh continuous
    training generation remains legal for agents, and reference evaluation
    requires separate new course draws, not the bank itself.
    """
    rng = np.random.default_rng(seed)
    parameters = np.column_stack((rng.uniform(.3, .8, (count, 3)),
                                  rng.uniform(1., 1.6, (count, 2))))
    return CourseBank.from_courses(Course(tuple(p[:3]), tuple(p[3:])) for p in parameters)
