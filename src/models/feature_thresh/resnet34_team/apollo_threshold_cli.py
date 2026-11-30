"""Native ResNet34 threshold engine; preserved row/column percentile algorithm."""
import argparse,sys
from pathlib import Path
ap=argparse.ArgumentParser()
for name in ('sku','side','patches','model','json','csv','percentile'):
    ap.add_argument('--'+name,required=True)
a=ap.parse_args()
import config as cfg
from core.patchcore import PatchCoreModel,load_memory_bank
from core.thresholds import compute_thresholds
p=float(a.percentile)
if not 0<p<=100:raise ValueError('Percentile must be in (0,100]')
cfg.DEFAULT_PERCENTILE=p
# Use same percentile for all grid cells (UI exposes one percentile only)
cfg.PERCENTILE_BY_ROW={}
cfg.PERCENTILE_BY_COLUMN={}
model=PatchCoreModel()
bank,meta=load_memory_bank(Path(a.model),model)
result=compute_thresholds(model,bank,meta,sku=a.sku,side=a.side,
    threshold_folder=Path(a.patches),json_path=Path(a.json),csv_path=Path(a.csv))
print('[RESNET34 V4] Saved thresholds:',a.json,flush=True)
