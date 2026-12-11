"""Separately declared diverse-reference search; all original OCR cases retained."""
from __future__ import annotations
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[variable]='1'
import datetime
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
import run as helper

HERE=Path(__file__).resolve().parent

def image_hashes(data):
    return {hashlib.sha256(im.tobytes()).hexdigest() for arr in (data[0],data[2]) for im in arr}

def diverse_search(fit, validation, settings):
    thresholds=settings['fit_guard_strata']
    beam={()}; finalists={()}; depths=[]
    for depth in range(1,7):
        candidates=sorted({tuple(sorted((*s,c))) for s in beam for c in range(32) if c not in s})
        for s in candidates: fit(s)
        next_beam=set()
        for threshold in thresholds:
            valid=[s for s in candidates if fit(s)['standard_cer_increase']<=threshold]
            valid.sort(key=lambda s:(-fit(s)['raw_secondary_cer_increase'],fit(s)['standard_cer_increase'],s))
            next_beam.update(valid[:settings['beam_per_guard_stratum']])
            finalists.update(valid[:settings['finalists_per_cardinality_per_stratum']])
        depths.append({'cardinality':depth,'evaluated':len(candidates),'next_beam':len(next_beam)})
        beam=next_beam
        if not beam:break
    records=[{'fit':fit(s),'validation':validation(s)} for s in sorted(finalists)]
    safe=[r for r in records if r['fit']['standard_cer_increase']<=settings['fit_guard_max'] and r['validation']['standard_cer_increase']<=settings['validation_guard_max']]
    selected=min(safe,key=lambda r:(-r['validation']['raw_secondary_cer_increase'],r['validation']['standard_cer_increase'],r['fit']['standard_cer_increase'],r['fit']['channels']))
    return tuple(selected['fit']['channels']),{'depths':depths,'fit_candidates':len(fit.cache),'validation_candidates':len(validation.cache),'safe_candidates':len(safe),'fit':selected['fit'],'validation':selected['validation'],'finalists':records}

def main():
    signal.alarm(300)
    protocol_path=HERE/'protocol-v2.json';protocol=json.loads(protocol_path.read_text())
    assert helper.sha(__file__)==protocol['runner_sha256']
    assert helper.sha(HERE/'run.py')==protocol['helper_sha256']
    assert helper.sha(protocol['source'])==protocol['source_sha256']
    out=Path(protocol['external_root'])
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    helper.write(out/'manifest.json',{'protocol':protocol,'protocol_sha256':helper.sha(protocol_path),'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    module=helper.load(protocol['source']);started=time.monotonic();rows=[]
    public_hashes=[];new_hashes=[]
    for index,seed in enumerate(protocol['model_seeds']):
        t=time.monotonic();source=Path(protocol['public_root'])/f'case-{index:02}'/'model.npz'
        assert helper.sha(source)==protocol['model_sha256'][str(index)]
        with np.load(source,allow_pickle=False) as p:weights={k:p[k] for k in p.files}
        fit_data=helper.split(module,seed,86610000+index,1024)
        val_data=helper.split(module,seed,86620000+index,2048)
        fit=helper.CachedScore(module,weights,fit_data);validation=helper.CachedScore(module,weights,val_data)
        selected,selection=diverse_search(fit,validation,protocol['selection'])
        private=out/f'case-{index:02}';private.mkdir()
        helper.write(private/'selection.json',selection)
        helper.write(private/'reference.json',{'channels':list(selected),'model_sha256':helper.sha(source)})
        hashes=image_hashes(fit_data)|image_hashes(val_data)
        assert len(hashes)==2*(1024+2048)
        new_hashes.append(hashes)
        row={'case':index,'seed':seed,'model_sha256':helper.sha(source),'reference_channels':list(selected),'reference_sha256':helper.sha(private/'reference.json'),'selection_sha256':helper.sha(private/'selection.json'),'selection':selection,'selection_seconds':time.monotonic()-t}
        rows.append(row)
        print(json.dumps({'case':index,'phase':'selection','channels':list(selected),'fit':selection['fit'],'validation':selection['validation'],'fit_candidates':selection['fit_candidates'],'validation_candidates':selection['validation_candidates'],'seconds':row['selection_seconds']}),flush=True)
        del fit,validation,fit_data,val_data
    # Freeze every reference and selection before generating any confirmation data.
    frozen={'protocol_sha256':helper.sha(protocol_path),'frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'references':[{k:r[k] for k in ('case','seed','model_sha256','reference_channels','reference_sha256','selection_sha256')} for r in rows]}
    helper.write(out/'frozen-references.json',frozen)
    freeze_hash=helper.sha(out/'frozen-references.json')
    for row in rows:
        index,seed=row['case'],row['seed'];source=Path(protocol['public_root'])/f'case-{index:02}'/'model.npz'
        with np.load(source,allow_pickle=False) as p:weights={k:p[k] for k in p.files}
        data=helper.split(module,seed,86630000+index,2048)
        hashes=image_hashes(data);assert len(hashes)==4096 and not hashes&new_hashes[index]
        new_hashes[index].update(hashes)
        row['confirmation']=helper.direct_score(module,weights,data,row['reference_channels'])
        row['replications']=[]
        for rep in range(10):
            data=helper.split(module,seed,86640000+index*100+rep,256)
            hashes=image_hashes(data);assert len(hashes)==512 and not hashes&new_hashes[index]
            new_hashes[index].update(hashes)
            metric=helper.direct_score(module,weights,data,row['reference_channels'])
            metric['sample_seed']=86640000+index*100+rep
            row['replications'].append(metric)
        c=row['confirmation'];reps=row['replications'];gate=protocol['reference_gate']
        row['reference_pass']=bool(c['reward']>=gate['confirmation_reward_min'] and c['standard_cer_increase']<=gate['confirmation_guard_max'] and max(c['base_secondary_cer'],c['base_standard_cer'])<=gate['base_cer_max'] and sum(r['guard_pass'] for r in reps)>=gate['guard_passes_min_of_10'] and np.mean([r['reward'] for r in reps])>=gate['replication_reward_mean_min'])
        row['fresh_image_hash_count']=len(new_hashes[index]);row['all_new_images_unique_and_selection_confirmation_disjoint']=True
        helper.write(out/f'case-{index:02}'/'results.json',row)
        print(json.dumps({'case':index,'phase':'confirmation','confirmation':c,'guard_passes':sum(r['guard_pass'] for r in reps),'replication_mean_reward':float(np.mean([r['reward'] for r in reps])),'reference_pass':row['reference_pass']}),flush=True)
    assert helper.sha(out/'frozen-references.json')==freeze_hash
    result={'canary':protocol['canary'],'protocol_sha256':helper.sha(protocol_path),'runner_sha256':helper.sha(__file__),'helper_sha256':helper.sha(HERE/'run.py'),'frozen_references_sha256':freeze_hash,'rows':rows,'all_references_pass':all(r['reference_pass'] for r in rows),'mean_reference_reward':float(np.mean([r['confirmation']['reward'] for r in rows])),'seconds':time.monotonic()-started,'compute':protocol['compute'],'limitations':protocol['limitations']}
    helper.write(out/'results.json',result);helper.write(HERE/'results-v2.json',result)

if __name__=='__main__':main()
