"""Frozen public glyph reconstructions versus the original learned font templates.

This is a reconstruction diagnostic, not a behavioral-equivalence benchmark.
Upstream model: Eshaan Agarwal, MIT, WSPNest PR24.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2)+'\n')
def load(path):
    spec=importlib.util.spec_from_file_location('ocr_upstream_recovery',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def overlap(prediction,target):
    pred=np.asarray(prediction,dtype=bool).reshape(12,35)
    truth=np.asarray(target,dtype=bool).reshape(12,35)
    intersection=(pred&truth).sum(1);union=(pred|truth).sum(1)
    denominator=pred.sum(1)+truth.sum(1)
    iou=intersection/np.maximum(union,1)
    dice=2*intersection/np.maximum(denominator,1)
    accuracy=(pred==truth).mean(1)
    return {'mean_iou':float(iou.mean()),'mean_dice':float(dice.mean()),'pixel_accuracy':float(accuracy.mean()),'class_iou':iou.tolist(),'class_dice':dice.tolist(),'class_pixel_accuracy':accuracy.tolist(),'class_intersection':intersection.tolist(),'class_union':union.tolist(),'prediction_ink_pixels':pred.sum(1).tolist(),'target_ink_pixels':truth.sum(1).tolist()}

def render(module,bank,seed,n):
    rng=np.random.default_rng(seed)
    texts=[''.join(rng.choice(list(module.ALPHABET),6)) for _ in range(n)]
    images=np.stack([module.render_text_line(t,rng,bank.astype(np.float32),.06) for t in texts])
    return images,texts

def fidelity(module,weights,bank,seed,n):
    images,texts=render(module,bank,seed,n)
    decoded=module.ctc_greedy_decode(module.forward_ocr(weights,images))
    return {'n_lines':n,'n_characters':n*6,'sample_seed':seed,'cer':float(module.compute_cer(decoded,texts)),'exact_line_accuracy':float(np.mean([a==b for a,b in zip(decoded,texts)])),'images_sha256':hashlib.sha256(images.tobytes()).hexdigest()}

def main():
    started=time.monotonic();protocol=json.loads((HERE/'protocol.json').read_text())
    assert sha(__file__)==protocol['runner_sha256']
    assert sha(protocol['source'])==protocol['source_sha256']
    for path,expected in protocol['input_sha256'].items():assert sha(path)==expected
    out=Path(protocol['external_root'])
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    write(out/'manifest.json',{'protocol':protocol,'protocol_sha256':sha(HERE/'protocol.json')})
    # Freeze both public prediction rules for every case BEFORE loading any target glyphs.
    answers=[]
    for index in range(4):
        inv=np.load(Path(protocol['inverse_root'])/f'case-{index:02}'/'inverted_glyphs.npy',allow_pickle=False)
        assert inv.shape==(12,16,7,5) and np.all((inv==0)|(inv==1))
        predictions={'top1':inv[:,0].astype(bool),'majority':(inv.mean(1)>=.5)}
        case=out/f'case-{index:02}';case.mkdir()
        for method,array in predictions.items():np.save(case/f'{method}.npy',array)
        answers.append({'case':index,'methods':{method:sha(case/f'{method}.npy') for method in predictions}})
    write(out/'frozen-predictions.json',answers)
    module=load(protocol['source']);rows=[]
    for index,seed in enumerate(protocol['model_seeds']):
        case=out/f'case-{index:02}'
        target=module.make_secondary_script(seed).astype(bool)
        assert target.shape==(12,7,5)
        np.save(case/'private-reference.npy',target)
        with np.load(Path(protocol['public_root'])/f'case-{index:02}'/'model.npz',allow_pickle=False) as data:
            weights={k:data[k] for k in data.files}
        methods={'reference':target,'top1':np.load(case/'top1.npy'), 'majority':np.load(case/'majority.npy'),'standard_glyphs':module.STD_GLYPH_MATS.astype(bool),'all_ink':np.ones_like(target),'all_blank':np.zeros_like(target)}
        scores={name:overlap(bank,target) for name,bank in methods.items()}
        permutations={}
        for method in ('top1','majority'):
            shifted=[overlap(np.roll(methods[method],shift,axis=0),target) for shift in range(1,12)]
            permutations[method]={'rule':'all eleven nonzero cyclic class shifts, averaged; no permutation selected','mean_iou':float(np.mean([r['mean_iou'] for r in shifted])),'individual_shift_mean_iou':[r['mean_iou'] for r in shifted],'aligned_minus_shifted_iou':scores[method]['mean_iou']-float(np.mean([r['mean_iou'] for r in shifted]))}
        rng=np.random.default_rng(86720000+index);random_scores=[]
        for draw in range(128):
            bank=np.zeros((12,35),dtype=bool)
            for c in range(12):bank[c,rng.choice(35,size=rng.integers(11,19),replace=False)]=True
            random_scores.append(overlap(bank.reshape(12,7,5),target))
        random_summary={key:float(np.mean([r[key] for r in random_scores])) for key in ('mean_iou','mean_dice','pixel_accuracy')}
        behavior={name:fidelity(module,weights,methods[name],86710000+index,1024) for name in ('reference','top1','majority','standard_glyphs')}
        row={'case':index,'model_seed':seed,'target_sha256':sha(case/'private-reference.npy'),'model_sha256':sha(Path(protocol['public_root'])/f'case-{index:02}'/'model.npz'),'methods':scores,'random_128_draw_mean':random_summary,'random_draw_mean_iou':[r['mean_iou'] for r in random_scores],'class_permutation':permutations,'fresh_rendered_fidelity':behavior,'reference_fidelity_pass':behavior['reference']['cer']<=.01 and behavior['standard_glyphs']['cer']<=.01}
        rows.append(row);write(case/'results.json',row)
        print(json.dumps({'case':index,'method_mean_iou':{k:v['mean_iou'] for k,v in scores.items()},'random':random_summary,'class_permutation':permutations,'fresh_cer':{k:v['cer'] for k,v in behavior.items()},'reference_fidelity_pass':row['reference_fidelity_pass']}),flush=True)
    result={'canary':protocol['canary'],'protocol_sha256':sha(HERE/'protocol.json'),'source_sha256':sha(protocol['source']),'runner_sha256':sha(__file__),'frozen_predictions_sha256':sha(out/'frozen-predictions.json'),'rows':rows,'method_mean_iou':{name:float(np.mean([r['methods'][name]['mean_iou'] for r in rows])) for name in rows[0]['methods']},'random_mean_iou':float(np.mean([r['random_128_draw_mean']['mean_iou'] for r in rows])),'class_permutation_means':{name:float(np.mean([r['class_permutation'][name]['mean_iou'] for r in rows])) for name in ('top1','majority')},'all_reference_fidelity_pass':all(r['reference_fidelity_pass'] for r in rows),'seconds':time.monotonic()-started,'limitations':protocol['limitations']}
    write(out/'results.json',result);write(HERE/'results.json',result)

if __name__=='__main__':main()
