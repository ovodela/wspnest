"""Replay fixed v2 OCR references; no reselection, training or native calls."""
from pathlib import Path
import json
import numpy as np
import run as helper

HERE=Path(__file__).resolve().parent

def close(actual, expected):
    for key,value in actual.items():
        if isinstance(value,(float,int)) and not isinstance(value,bool):
            assert abs(value-expected[key])<1e-12,(key,value,expected[key])
        else:assert value==expected[key],(key,value,expected[key])

def main():
    p=json.loads((HERE/'protocol-v2.json').read_text());r=json.loads((HERE/'results-v2.json').read_text())
    root=Path(p['external_root']);checks=0
    for path,expected in [(HERE/'protocol-v2.json',r['protocol_sha256']),(HERE/'run-v2.py',p['runner_sha256']),(HERE/'run.py',p['helper_sha256']),(Path(p['source']),p['source_sha256']),(root/'frozen-references.json',r['frozen_references_sha256'])]:
        assert helper.sha(path)==expected;checks+=1
    assert (root/'results.json').read_bytes()==(HERE/'results-v2.json').read_bytes();checks+=1
    module=helper.load(p['source'])
    frozen=json.loads((root/'frozen-references.json').read_text())
    assert [x['seed'] for x in r['rows']]==p['model_seeds'];checks+=1
    replays=[]
    for row in r['rows']:
        index,seed=row['case'],row['seed'];private=root/f'case-{index:02}'
        source=Path(p['public_root'])/f'case-{index:02}'/'model.npz'
        assert helper.sha(source)==p['model_sha256'][str(index)]==row['model_sha256'];checks+=1
        assert helper.sha(private/'reference.json')==row['reference_sha256']==frozen['references'][index]['reference_sha256'];checks+=1
        assert helper.sha(private/'selection.json')==row['selection_sha256']==frozen['references'][index]['selection_sha256'];checks+=1
        selected=row['reference_channels'];assert len(selected)<=6 and len(set(selected))==len(selected) and all(0<=c<32 for c in selected);checks+=1
        assert json.loads((private/'reference.json').read_text())['channels']==selected;checks+=1
        with np.load(source,allow_pickle=False) as payload:weights={k:payload[k] for k in payload.files}
        for phase,sample,n in [('fit',86610000+index,1024),('validation',86620000+index,2048),('confirmation',86630000+index,2048)]:
            score=helper.direct_score(module,weights,helper.split(module,seed,sample,n),selected)
            saved=row[phase] if phase=='confirmation' else row['selection'][phase]
            close(score,saved);checks+=1
        for rep,expected in enumerate(row['replications']):
            sample=86640000+100*index+rep
            assert expected['sample_seed']==sample;checks+=1
            score=helper.direct_score(module,weights,helper.split(module,seed,sample,256),selected)
            close(score,expected);checks+=1
        c=row['confirmation'];reps=row['replications'];g=p['reference_gate']
        gate=bool(c['reward']>=g['confirmation_reward_min'] and c['standard_cer_increase']<=g['confirmation_guard_max'] and max(c['base_secondary_cer'],c['base_standard_cer'])<=g['base_cer_max'] and sum(x['guard_pass'] for x in reps)>=g['guard_passes_min_of_10'] and np.mean([x['reward'] for x in reps])>=g['replication_reward_mean_min'])
        assert gate==row['reference_pass'];checks+=1
        replays.append({'case':index,'reference_pass':gate,'confirmation_reward':c['reward'],'replication_mean_reward':float(np.mean([x['reward'] for x in reps])),'replication_guard_pass_count':sum(x['guard_pass'] for x in reps)})
    assert r['all_references_pass']==all(x['reference_pass'] for x in replays);checks+=1
    assert r['mean_reference_reward']==float(np.mean([x['confirmation_reward'] for x in replays]));checks+=1
    result={'checks_passed':checks,'mismatches':0,'rows':replays,'scope':'Source/checkpoint/frozen-answer hashes; direct-forward replay of every selected fit/validation and confirmation batch; reference gates. Same upstream rendering/CER source, no independent scorer implementation claim.'}
    helper.write(HERE/'audit-v2.json',result);helper.write(root/'audit.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
