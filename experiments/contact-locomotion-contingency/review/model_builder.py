"""Pinned source walker with four visible static box platforms; no underfloor."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
SOURCE_SHA256='9cf4d0bf559ad59278330aa7ea251c53820c2d676c2b14eaf376c21d1a3b714b'


@dataclass(frozen=True)
class Course:
    gaps: tuple=(0.,0.,0.)
    middle_lengths: tuple=(1.3,1.3)

    @property
    def edges(self):
        if len(self.gaps)!=3 or len(self.middle_lengths)!=2:
            raise ValueError('Three gaps and two intermediate landing lengths required')
        if any(g<0 for g in self.gaps) or any(l<=0 for l in self.middle_lengths):
            raise ValueError('Gaps nonnegative and platform lengths positive')
        out=[(-4.,1.5)]
        for gap,length in zip(self.gaps,(*self.middle_lengths,3.)):
            left=out[-1][1]+gap;out.append((left,left+length))
        return tuple(out)

    @property
    def goal_x(self):return self.edges[-1][1]-.6


def build_xml(course=Course()):
    source=(HERE/'assets/walker-source.xml').read_bytes()
    if hashlib.sha256(source).hexdigest()!=SOURCE_SHA256:raise ValueError('Source XML pin changed')
    tree=ET.fromstring(source)
    tree.find('option').set('timestep','0.0025')
    # Source plane caps4contacts/4pairs are insufficient for box seams. Remove
    # resource caps so MJX allocates all28 box/capsule pairs and up to56 points.
    custom=tree.find('custom')
    for item in list(custom):
        if item.get('name') in {'max_contact_points','max_geom_pairs'}:custom.remove(item)
    world=tree.find('worldbody');floor=world.find("geom[@name='floor']")
    if floor is None:raise ValueError('Expected exactly the pinned source floor')
    index=list(world).index(floor);world.remove(floor)
    for i,(left,right) in enumerate(course.edges):
        platform=ET.Element('geom',name=f'platform{i}',type='box',conaffinity='1',
           pos=f'{(left+right)/2:.17g} 0 -0.2',size=f'{(right-left)/2:.17g} 0.8 0.2',material='grid')
        world.insert(index+i,platform)
    return ET.tostring(tree,encoding='unicode')


def make_model(course=Course()):
    import mujoco
    assets={f'common/{path.name}':path.read_bytes() for path in (HERE/'assets/common').glob('*.xml')}
    model=mujoco.MjModel.from_xml_string(build_xml(course),assets)
    if (model.nq,model.nv,model.nu)!=(9,9,6):raise ValueError('Source robot dimensions changed')
    return model
