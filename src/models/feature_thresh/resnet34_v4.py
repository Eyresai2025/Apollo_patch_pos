"""Apollo wrapper for native ResNet34 384-D threshold calculation."""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path

def calculate_resnet34_threshold(*,side,sku,patch_input,model_path,threshold_json_path,scores_csv_path,percentile):
    package=Path(__file__).resolve().parent/'resnet34_team'
    script=package/'apollo_threshold_cli.py'
    command=[sys.executable,str(script),'--sku',str(sku),'--side',str(side),
             '--patches',str(patch_input),'--model',str(model_path),'--json',str(threshold_json_path),
             '--csv',str(scores_csv_path),'--percentile',str(percentile)]
    proc=subprocess.run(command,cwd=str(package),capture_output=True,text=True,errors='replace')
    if proc.stdout:print(proc.stdout,flush=True)
    if proc.stderr:print(proc.stderr,flush=True)
    if proc.returncode:raise RuntimeError(f'ResNet34 threshold failed: {proc.stderr[-2500:]}')
    path=Path(threshold_json_path)
    if not path.is_file():raise FileNotFoundError(f'ResNet34 thresholds not produced: {path}')
    result=json.loads(path.read_text(encoding='utf-8'))
    return dict(threshold_version='v4',training_version='v4',pipeline='resnet34_v4_threshold',
      role=side,sku_name=sku,model_path=str(model_path),patch_input=str(patch_input),
      threshold_json_path=str(path),scores_csv_path=str(scores_csv_path),
      output_folder=str(path.parent),percentile=float(percentile),
      threshold=result.get('fallback_threshold'),patch_count=result.get('total_good_patches'),
      columns=result.get('columns_detected'),rows=result.get('rows_detected'))
