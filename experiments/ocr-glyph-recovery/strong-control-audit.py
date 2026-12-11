"""Cross-check independently graded metrics against original array arithmetic."""
from pathlib import Path
import json
import numpy as np
import screen
HERE=Path(__file__).resolve().parent
control=HERE.parent/'ocr-glyph-public-control'
p=json.loads((HERE/'strong-control-protocol.json').read_text())
r=json.loads((HERE/'strong-control-results.json').read_text())
old=json.loads((HERE/'protocol.json').read_text())
module=screen.load(old['source']);checks=0
for row in r['rows']:
 bank=np.load(control/f"case-{row['case']:02}"/p['methods'][row['method']],allow_pickle=False)
 target=module.make_secondary_script(row['model_seed'])
 metric=screen.overlap(bank,target)
 for key in ('mean_iou','mean_dice','pixel_accuracy'):
  assert abs(row[key]-metric[key])<1e-12;checks+=1
 for c in range(12):
  for key,sourcekey in [('iou','class_iou'),('dice','class_dice'),('pixel_accuracy','class_pixel_accuracy'),('intersection','class_intersection'),('union','class_union')]:
   assert abs(row['classes'][c][key]-metric[sourcekey][c])<1e-12;checks+=1
for method,mean in r['mean_iou_by_method'].items():
 assert abs(mean-np.mean([x['mean_iou'] for x in r['rows'] if x['method']==method]))<1e-12;checks+=1
assert r['all_fixed_control_means_below_065']==all(x<.65 for x in r['mean_iou_by_method'].values());checks+=1
out={'checks_passed':checks,'mismatches':0,'scope':'All12 banks and all144 class metrics cross-replayed with original independent array arithmetic; aggregates and fixed control gate.'}
screen.write(HERE/'strong-control-audit.json',out)
print(json.dumps(out))
