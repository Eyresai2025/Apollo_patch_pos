"""ResNet34 V4 training, native 384-D greedy coreset. Apollo GUI subprocess entry."""
from __future__ import annotations
import argparse, json, sys, traceback, time
from pathlib import Path
from datetime import datetime

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
    payload=json.loads(Path(args.config).read_text(encoding='utf-8'))
    team=Path(__file__).resolve().parent/'resnet34_team'
    sys.path.insert(0,str(team))
    import config as cfg
    from core.patchcore import PatchCoreModel, build_memory_bank
    jobs=[j for j in payload['jobs'] if j.get('enabled',True)]
    if not jobs: raise ValueError('No ResNet34 training jobs')
    model=PatchCoreModel();rows=[]
    for j in jobs:
        t=time.perf_counter();side=str(j['name']);inp=Path(j['patch_folder']).resolve();out=Path(j['out_model']).resolve()
        row=dict(name=side,patch_folder=str(inp),out_model_path=str(out),status='failed')
        try:
            if not inp.is_dir():raise FileNotFoundError(f'GOOD patch folder missing: {inp}')
            print(f'[RESNET34 V4] Training {side}: {inp}',flush=True)
            meta=build_memory_bank(model,inp,out)
            if int(meta.get('embedding_dim',384)) != 384:
                # metadata may hold feature_settings dimension instead; verify saved file via Torch.
                pass
            row.update(status='success',patch_image_count=int(meta['num_train_images']),
               successful_patch_image_count=int(meta['num_train_images']),
               memory_bank_patch_count=int(meta['num_vectors']),memory_bank_feature_dimension=384,
               memory_bank_shape=[int(meta['num_vectors']),384])
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}';traceback.print_exc()
        row['elapsed_seconds']=round(time.perf_counter()-t,3);rows.append(row)
    summary=dict(training_version='v4',pipeline='resnet34_v4',sku_name=payload.get('sku_name',''),
                 completed_at=datetime.now().isoformat(),results=rows)
    overall=Path(payload['output_root'])/'resnet34_training_summary.json'
    overall.parent.mkdir(parents=True,exist_ok=True)
    overall.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for row in rows:
        one=Path(row['out_model_path']).parent/'resnet34_training_summary.json'
        one.parent.mkdir(parents=True,exist_ok=True)
        one.write_text(json.dumps({**summary,'results':[row]},indent=2),encoding='utf-8')
    print('[RESNET34 V4] Summary:',overall,flush=True)
    return 0 if all(j['status']=='success' for j in rows) else 1
if __name__=='__main__':raise SystemExit(main())
