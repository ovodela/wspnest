"""Independent complete-cohort grading; no feedback to the public implementer."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np

HERE=Path(__file__).resolve().parent
CONTROL=HERE.parent/'ocr-glyph-public-control'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def metric(bank,target):
    # Separate set-based metric implementation; no import of screen.overlap.
    rows=[]
    for c in range(12):
        predicted=set(np.flatnonzero(bank[c].reshape(-1)))
        truth=set(np.flatnonzero(target[c].reshape(-1)))
        intersection=len(predicted&truth);union=len(predicted|truth)
        rows.append({'class':c,'intersection':intersection,'union':union,'iou':intersection/union if union else 1.,'dice':2*intersection/(len(predicted)+len(truth)) if predicted or truth else 1.,'pixel_accuracy':1-len(predicted^truth)/35,'predicted_ink':len(predicted),'target_ink':len(truth)})
    return {'mean_iou':sum(r['iou'] for r in rows)/12,'mean_dice':sum(r['dice'] for r in rows)/12,'pixel_accuracy':sum(r['pixel_accuracy'] for r in rows)/12,'classes':rows}

def main():
    protocol_path=HERE/'strong-control-protocol.json';protocol=json.loads(protocol_path.read_text())
    assert sha(__file__)==protocol['grader_sha256']
    output=HERE/'strong-control-results.json'
    if output.exists():raise FileExistsError('Preserve original grading results')
    manifest_path=CONTROL/'frozen-manifest.json'
    if not manifest_path.exists():raise RuntimeError('Wait for complete frozen cohort; partial outcomes must not be graded')
    frozen=json.loads(manifest_path.read_text())
    expected={f'case-{i:02}' for i in range(4)}
    assert set(frozen)==expected
    checks=0;file_hashes={}
    for case,files in frozen.items():
        assert set(files)==set(protocol['required_manifest_files']);checks+=1
        for name,expected_hash in files.items():
            file=CONTROL/case/name
            assert sha(file)==expected_hash;checks+=1;file_hashes[str(file)]=expected_hash
    baseline=json.loads((HERE/'protocol.json').read_text())
    assert sha(CONTROL/'protocol.json')==protocol['control_protocol_sha256'];checks+=1
    assert sha(CONTROL/'solve.py')==protocol['control_source_sha256'];checks+=1
    assert sha(HERE/'protocol.json')==protocol['initial_recovery_protocol_sha256'];checks+=1
    assert sha(baseline['source'])==baseline['source_sha256'];checks+=1
    # Read and check ALL declared public inputs/answers before deriving a private target.
    prepared=[]
    for index,seed in enumerate(baseline['model_seeds']):
        case=f'case-{index:02}';folder=CONTROL/case
        report=json.loads((folder/'results.json').read_text())
        assert report['case']==index and report['solver_sha256']==protocol['control_source_sha256'];checks+=1
        for name,expected_hash in report['input_sha256'].items():
            path=Path(baseline['public_root'])/case/name
            assert sha(path)==expected_hash;checks+=1;file_hashes[str(path)]=expected_hash
        assert report['input_sha256']['model.npz']==baseline['input_sha256'][str(Path(baseline['public_root'])/case/'model.npz')];checks+=1
        methods={name:np.load(folder/filename,allow_pickle=False) for name,filename in protocol['methods'].items()}
        for name,bank in methods.items():
            assert bank.shape==(12,7,5) and np.all((bank==0)|(bank==1));checks+=1
        assert np.array_equal(np.asarray(json.loads((folder/'answer.json').read_text())['glyphs']),methods['primary_expected_iou']);checks+=1
        old=Path(baseline['inverse_root'])/case/'inverted_glyphs.npy'
        assert sha(old)==baseline['input_sha256'][str(old)];checks+=1
        assert np.array_equal(np.load(old,allow_pickle=False)[:,0],methods['old_maximum_margin']);checks+=1
        prepared.append((index,seed,methods,report))
    spec=importlib.util.spec_from_file_location('upstream_glyph_grader',baseline['source']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for index,seed,methods,report in prepared:
        target=module.make_secondary_script(seed).astype(bool)
        standard=module.STD_GLYPH_MATS.astype(bool).reshape(12,35)
        for name,bank in methods.items():
            flattened=bank.astype(bool).reshape(12,35)
            densities=flattened.sum(1)
            std_distance=np.count_nonzero(flattened[:,None,:]!=standard[None,:,:],axis=-1)
            pair=np.count_nonzero(flattened[:,None,:]!=flattened[None,:,:],axis=-1)
            rows.append({'case':index,'model_seed':seed,'method':name,'answer_sha256':sha(CONTROL/f'case-{index:02}'/protocol['methods'][name]),'target_array_sha256':hashlib.sha256(target.tobytes()).hexdigest(),'binary_shape_valid':True,'density_11_to_18':bool(np.all((densities>=11)&(densities<=18))),'minimum_distance_from_standard':int(std_distance.min()),'minimum_pairwise_distance':int(pair[np.triu_indices(12,1)].min()),'public_solver_seconds':report['runtime_seconds'],**metric(bank,target)})
    means={name:float(np.mean([r['mean_iou'] for r in rows if r['method']==name])) for name in protocol['methods']}
    previous=json.loads((HERE/'results.json').read_text())
    for row in rows:
        if row['method']=='old_maximum_margin':
            assert abs(row['mean_iou']-previous['rows'][row['case']]['methods']['top1']['mean_iou'])<1e-12;checks+=1
    result={'status':'complete frozen cohort independently graded; no per-case method selection','canary':baseline['canary'],'grading_protocol_sha256':sha(protocol_path),'grader_sha256':sha(__file__),'control_manifest_sha256':sha(manifest_path),'control_source_sha256':protocol['control_source_sha256'],'control_protocol_sha256':protocol['control_protocol_sha256'],'input_and_answer_sha256':file_hashes,'checks_passed':checks,'rows':rows,'mean_iou_by_method':means,'all_fixed_control_means_below_065':all(x<.65 for x in means.values()),'limitations':protocol['limitations']}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'checks_passed':checks,'mean_iou_by_method':means,'all_fixed_control_means_below_065':result['all_fixed_control_means_below_065'],'rows':[{'case':r['case'],'method':r['method'],'mean_iou':r['mean_iou'],'density_11_to_18':r['density_11_to_18'],'minimum_distance_from_standard':r['minimum_distance_from_standard'],'minimum_pairwise_distance':r['minimum_pairwise_distance']} for r in rows]},indent=2))

if __name__=='__main__':main()
