"""Apollo adapter for the supplied AI-team SubPatch training implementation.
Consumes Patch Creation images directly; never imports augmentation data.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.config).read_text(encoding='utf-8'))
    team_dir = Path(__file__).resolve().parent / 'subpatch_team'
    sys.path.insert(0, str(team_dir))
    import config as cfg
    from core.patchcore import PatchCoreModel, build_memory_bank

    jobs = [j for j in payload.get('jobs', []) if j.get('enabled', True)]
    if not jobs:
        raise ValueError('No SubPatch training jobs were selected')
    model = PatchCoreModel()
    results = []
    for job in jobs:
        start = time.perf_counter()
        name = str(job['name'])
        src = Path(job['patch_folder']).resolve()
        out = Path(job['out_model']).resolve()
        row = {'name': name, 'patch_folder': str(src), 'out_model_path': str(out), 'status': 'failed'}
        try:
            if not src.is_dir():
                raise FileNotFoundError(f'Patch Creation folder missing: {src}')
            if not any(f.suffix.lower() in cfg.IMAGE_EXTENSIONS for f in src.rglob('*') if f.is_file()):
                raise FileNotFoundError(f'No Patch Creation images in {src}')
            print(f'[SUBPATCH] Training {name}: {src}', flush=True)
            meta = build_memory_bank(model, src, out)
            row.update(status='success', patch_image_count=int(meta.get('num_train_images', 0)),
                       successful_patch_image_count=int(meta.get('num_train_images', 0)),
                       memory_bank_patch_count=int(meta.get('num_vectors', 0)),
                       memory_bank_feature_dimension=int(meta.get('embedding_dim', 0)),
                       memory_bank_shape=[int(meta.get('num_vectors', 0)), int(meta.get('embedding_dim', 0))])
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
            traceback.print_exc()
        row['elapsed_seconds'] = round(time.perf_counter() - start, 3)
        results.append(row)
    out_root = Path(payload['output_root'])
    summary = {'training_version': 'v3', 'pipeline': 'subpatch_v3',
               'sku_name': payload.get('sku_name', ''), 'completed_at': datetime.now().isoformat(),
               'results': results}
    summary_path = out_root / 'subpatch_training_summary.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for row in results:
        per_side_path = Path(row['out_model_path']).parent / 'subpatch_training_summary.json'
        per_side_path.parent.mkdir(parents=True, exist_ok=True)
        per_side_path.write_text(json.dumps({**summary, 'results':[row]}, indent=2), encoding='utf-8')
    print(f'[SUBPATCH] Summary saved: {summary_path}', flush=True)
    return 0 if all(row['status'] == 'success' for row in results) else 1

if __name__ == '__main__':
    raise SystemExit(main())
