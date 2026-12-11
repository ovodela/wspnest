"""Independent NumPy replay of fixed finite-domain restoration screens."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks=0
for dirname,source,protocol in [('dev','screen.py','protocol.json'),('dev-v2','screen-v2.py','protocol-v2.json')]:
    root=HERE/dirname
    manifest=json.loads((root/'manifest.json').read_text())
    report=json.loads((root/'results.json').read_text())
    assert sha(HERE/source)==manifest['source_sha256']; checks+=1
    assert sha(HERE/protocol)==manifest['protocol_sha256']; checks+=1
    assert sha(root/'manifest.json')==report['manifest_sha256']; checks+=1
    assert [r['seed'] for r in report['rows']]==manifest['protocol']['seeds']; checks+=1
    for row in report['rows']:
        p=root/f"{row['seed']}.npz"
        assert sha(p)==row['artifact_sha256']; checks+=1
        d=dict(np.load(p,allow_pickle=False)); x=d['x']
        assert x.shape==(256,8) and len(np.unique(x,axis=0))==256; checks+=1
        y=np.where(x[:,-1]<0,x[:,0]*x[:,1]>0,x[:,2]>0)
        assert np.array_equal(d['y'],y); checks+=1
        # Float64 throughout, independently derived layer application.
        hidden=x.astype(float)
        for suffix in ('1','2'):
            hidden=np.maximum(np.einsum('bi,oi->bo',hidden,d['W'+suffix].astype(float))+d['b'+suffix],0)
        for label,delta in [('base',np.zeros(32)),('reference',d['reference_delta']),('public',d['public_delta'])]:
            assert np.count_nonzero(delta)<=4 and np.max(np.abs(delta))<=row['delta_bound']+1e-6; checks+=1
            pred=(hidden@(d['w']+delta)+d['b'][0])>0
            for context in (-1,1):
                mask=x[:,-1]==context
                actual=float(np.mean(pred[mask]==y[mask]))
                assert actual==row[label][str(context)],(dirname,row['seed'],label,context,actual); checks+=1
print(json.dumps({'checks_passed':checks,'mismatches':0,'scope':'all eight saved cases, exact input domain, independent float64 forward, support and bound, source/protocol/artifact hashes'}))
