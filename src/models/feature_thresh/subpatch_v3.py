"""Apollo adapter for AI-team SubPatch Stage 03, isolated in a subprocess."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path


def calculate_subpatch_threshold(*, side, sku, patch_input, model_path,
                                 threshold_json_path, scores_csv_path, percentile):
    package = Path(__file__).resolve().parent / 'subpatch_team'
    cmd = [sys.executable, str(package / 'apollo_threshold_cli.py'),
           '--sku', str(sku), '--side', str(side),
           '--patches', str(patch_input), '--model', str(model_path),
           '--json', str(threshold_json_path), '--csv', str(scores_csv_path),
           '--percentile', str(percentile)]
    result = subprocess.run(cmd, cwd=str(package), text=True, capture_output=True,
                            errors='replace')
    if result.stdout:
        print(result.stdout, flush=True)
    if result.stderr:
        print(result.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError(f'SubPatch threshold failed for {side} (exit {result.returncode}).\n{result.stderr[-3000:]}')
    path = Path(threshold_json_path)
    if not path.is_file():
        raise FileNotFoundError(f'SubPatch did not produce thresholds JSON: {path}')
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        'threshold_version': 'v3', 'training_version': 'v3',
        'pipeline': 'subpatch_v3_threshold', 'role': side, 'sku_name': sku,
        'model_path': str(model_path), 'patch_input': str(patch_input),
        'threshold_json_path': str(path), 'scores_csv_path': str(scores_csv_path),
        'output_folder': str(path.parent), 'percentile': float(percentile),
        'threshold': payload.get('fallback_threshold'),
        'patch_count': payload.get('total_good_patches'),
        'columns': payload.get('columns_detected'), 'rows': payload.get('rows_detected'),
    }
