"""Apollo integration entry point. Keeps supplied crop/measurement algorithms unchanged."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from laser_pipeline import crop_paths, load_config, main as pipeline_main, validate_inputs


def create_display_cache(cfg):
    """Native-coordinate 8-bit display-only memmap; never modifies measurement input."""
    image_path, _ = crop_paths(cfg)
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        raise ValueError(f"Cannot read cropped reflectance: {image_path}")
    target = cfg['_paths']['output_dir'] / 'display.npy'
    temp = target.with_suffix('.tmp.npy')
    h, w = raw.shape
    sample = raw[::max(1,h//1200), ::max(1,w//1200)]
    lo, hi = np.percentile(sample, [1, 99.5])
    if hi <= lo:
        lo, hi = float(sample.min()), float(sample.max())
    mm = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=raw.shape)
    for y in range(0,h,256):
        part = raw[y:y+256]
        if raw.dtype == np.uint8:
            mm[y:y+256] = part
        elif hi > lo:
            mm[y:y+256] = np.clip((part.astype(np.float32)-lo)*255/(hi-lo),0,255).astype(np.uint8)
        else:
            mm[y:y+256] = 0
    mm.flush()
    del mm, raw
    os.replace(temp,target)
    print(f'[DISPLAY] Native crop {w} x {h}; display cache saved.', flush=True)


def make_result_previews(cfg):
    """Write bounded display-only JPEGs for the Qt result view."""
    out=cfg['_paths']['output_dir']; previews=out/'ui_previews'; previews.mkdir(exist_ok=True)
    files=[]
    overlay=out/'detections'/'detection_overlay.png'
    if overlay.is_file(): files.append((overlay,'detection_overlay'))
    for name in ('defect_full_preview','defect_zoom_preview','subpixel_edge_overlay','depth_normal_residual_map'):
        for path in (out/'measurements').glob('*/'+name+'.png'):
            files.append((path,path.parent.name+'_'+name))
    for path,name in files:
        try:
            img=cv2.imread(str(path),cv2.IMREAD_REDUCED_COLOR_4 if path.stat().st_size>10_000_000 else cv2.IMREAD_COLOR)
            if img is None: continue
            h,w=img.shape[:2]; scale=min(1.,1600/max(h,w))
            if scale<1: img=cv2.resize(img,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(previews/(name+'.jpg')),img)
        except Exception as exc: print(f'[PREVIEW WARNING] {path}: {exc}',file=sys.stderr)


def check_recipe(cfg):
    recipe = json.loads(cfg['_paths']['crop_recipe'].read_text(encoding='utf-8-sig'))
    if recipe.get('schema') == 'sidewall1_new_2' or 'FAST_R_V2' in cfg['_paths']['crop_recipe'].name.upper():
        raise ValueError('Apollo V2 recipe uses a different stretched-domain detector. Use an AI-team-compatible laser crop recipe (or validated V1 recipe). V2 laser crop compatibility is not established.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--mode',required=True,choices=['all','crop','measure'])
    p.add_argument('--stats',action='append',default=[])
    a = p.parse_args()
    cfg = load_config(a.config)
    check_recipe(cfg)
    required=['plyfile','matplotlib'] + (['ultralytics'] if a.mode=='all' else [])
    missing=[m for m in required if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError('Missing laser dependencies: '+', '.join(missing)+'. Install in the same Apollo Python environment.')
    # Manual crop also checks calibration and speed before expensive processing.
    validate_inputs(cfg,for_crop=a.mode in ('crop','all'),for_measure=True,for_segment=a.mode=='all')
    sys.argv = [str(Path(__file__).with_name('laser_pipeline.py')), '--config',str(a.config),'--mode',a.mode]
    for f in a.stats:
        sys.argv += ['--stats',f]
    code = 0
    try:
        pipeline_main()
    except SystemExit as exc:
        code = int(exc.code or 0)
    if a.mode in ('crop','all'):
        # Partial defect measurement errors still have a valid crop and summary.
        crop, _ = crop_paths(cfg)
        if crop.is_file():
            try:
                create_display_cache(cfg)
            except Exception as exc:
                print(f'[DISPLAY ERROR] {exc}',file=sys.stderr,flush=True)
                if a.mode=='crop':
                    raise
    if a.mode in ('all','measure'):
        try: make_result_previews(cfg)
        except Exception as exc: print(f'[PREVIEW WARNING] {exc}',file=sys.stderr)
    return code

if __name__ == '__main__':
    sys.exit(main())
