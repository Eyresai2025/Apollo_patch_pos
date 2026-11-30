"""Apollo New SKU Version 3: three-image SubPatch dataset preparation.

Uses the existing Apollo crop engine and the train/test, edge-covering patch
logic from the AI-team 01_crop_patch_dataset.py. No camera or PLC calls.
"""
from __future__ import annotations
import json
import re
import shutil
from pathlib import Path
import cv2
from . import apollo_crop_module as acm

SIDES = ('sidewall1', 'sidewall2', 'tread', 'innerwall', 'bead')
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def _sort_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', path.name)]


def images_in(folder):
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS
                   and '_cropped' not in p.stem), key=_sort_key) if folder.is_dir() else []


def _nearest(value, multiple=448):
    return max(multiple, int(value / multiple + .5) * multiple)


def _patch_image(img, folder, stem, size=448, step=448):
    h, w = img.shape[:2]
    if h < size or w < size:
        raise ValueError(f'Crop {w}x{h} smaller than patch size {size}')
    ys = list(range(0, h-size+1, step))
    xs = list(range(0, w-size+1, step))
    if ys[-1] != h-size: ys.append(h-size)
    if xs[-1] != w-size: xs.append(w-size)
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for ri,y in enumerate(ys):
        for ci,x in enumerate(xs):
            target = folder / f'{stem}__r{ri:03d}_c{ci:03d}.png'
            if not cv2.imwrite(str(target), img[y:y+size, x:x+size]):
                raise OSError(f'Unable to write patch: {target}')
            count += 1
    return count


def _write_patches(crop, out, side, index, source, split, size, stride):
    image = cv2.imread(str(crop), cv2.IMREAD_UNCHANGED)
    if image is None: raise RuntimeError(f'Unable to open crop {crop}')
    h,w = image.shape[:2]
    nh,nw = _nearest(h, size),_nearest(w, size)
    if (h,w)!=(nh,nw):
        image=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if nh*nw < h*w else cv2.INTER_LINEAR)
    stem = f'{side}_img{index+1}_cropped'
    crop_target = out/'cropped'/side/f'{stem}.png'
    crop_target.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(crop_target),image): raise OSError(f'Could not save {crop_target}')
    dst = out / ('TRAIN_DATASET' if split == 'train' else 'TEST_DATASET') / side
    patches = _patch_image(image,dst,stem,size,stride)
    return {'source':str(source),'crop':str(crop_target),'split':split,'patch_count':patches,'resized_width':nw,'resized_height':nh}


def prepare_dataset(*, src, out, sides, templates, recipes, calibrations,
                    size=448, stride=448, progress=None):
    """Run 2:1 split for first three images per side; return a run summary.

    NOTE: images are paired across sides by *sorted position*, not filename.
    Caller must ensure folders contain images for the same three tyres in order.
    """
    tell = progress or (lambda message: None)
    src,out=Path(src).resolve(),Path(out).resolve()
    sides=[s for s in SIDES if s in sides]
    if not sides: raise ValueError('Select at least one inspection side')
    if size < 1 or stride < 1: raise ValueError('Patch size and stride must be positive')
    if not src.is_dir(): raise FileNotFoundError(f'Dataset source folder missing: {src}')
    if out == src or out in src.parents or any(out == src / side or (src / side) in out.parents for side in SIDES):
        raise ValueError('Output folder cannot overwrite any input side folder')
    image_map = {s: images_in(src/s)[:3] for s in SIDES}
    for s in sides:
        if len(image_map[s]) != 3:
            raise ValueError(f'{s} must contain at least three images. Found {len(image_map[s])} under {src/s}')
    requires_sw1 = 'sidewall1' in sides or any(s in sides for s in ('tread','innerwall','bead'))
    if requires_sw1 and len(image_map['sidewall1']) != 3:
        raise ValueError('Tread/Innerwall/Bead require three matching Sidewall 1 images for R anchors')
    for side in ('sidewall1','sidewall2'):
        if side in sides or (side=='sidewall1' and requires_sw1):
            for name,path in [('R template',templates.get(side)),('fast R recipe',recipes.get(side))]:
                if not path or not Path(path).is_file(): raise FileNotFoundError(f'{side} {name} missing: {path}')
    for side in ('tread','innerwall','bead'):
        if side in sides and (not calibrations.get(side) or not Path(calibrations[side]).is_file()):
            raise FileNotFoundError(f'{side} offset calibration missing: {calibrations.get(side)}')
    # Prevent silently using an existing dataset with colliding patch names.
    if any((out / group).exists() for group in ('TRAIN_DATASET','TEST_DATASET','cropped')):
        raise FileExistsError(f'Dataset output already exists: {out}. Select a NEW empty output folder.')
    out.mkdir(parents=True,exist_ok=True)
    temp_root = out / '_temp_subpatch_v3'
    results=[]; errors=[]; anchors={}
    try:
        if requires_sw1:
            for i,img in enumerate(image_map['sidewall1']):
                tell(f'[Sidewall 1 anchor {i+1}/3] {img.name}')
                scratch=temp_root/'sidewall1'/f'img{i+1}'
                try:
                    result=acm.crop_resize_sidewall_image(img,scratch,side='sidewall1',
                        r_template_path=templates['sidewall1'],r_recipe_path=recipes['sidewall1'],
                        r_detection_method='fast',r_fast_fallback_to_tiled=True,
                        resize_width=None,resize_height=None,clear_output=True)
                    anchors[i]=dict(result.r_anchor or {})
                    if not anchors[i]: raise RuntimeError('Sidewall1 returned no R anchor')
                    if 'sidewall1' in sides:
                        row=_write_patches(result.raw_crop_path,out,'sidewall1',i,img,
                                           'train' if i<2 else 'test',size,stride)
                        results.append({'side':'sidewall1',**row})
                        tell(f"  => {row['split']}: {row['patch_count']} patches")
                except Exception as exc:
                    errors.append(f'sidewall1 image {i+1}: {exc}'); tell(f'[FAIL] {errors[-1]}')
                finally: shutil.rmtree(scratch,ignore_errors=True)
        if 'sidewall2' in sides:
            for i,img in enumerate(image_map['sidewall2']):
                tell(f'[Sidewall 2 {i+1}/3] {img.name}')
                scratch=temp_root/'sidewall2'/f'img{i+1}'
                try:
                    result=acm.crop_resize_sidewall_image(img,scratch,side='sidewall2',
                        r_template_path=templates['sidewall2'],r_recipe_path=recipes['sidewall2'],
                        r_detection_method='fast',r_fast_fallback_to_tiled=True,
                        resize_width=None,resize_height=None,clear_output=True)
                    row=_write_patches(result.raw_crop_path,out,'sidewall2',i,img,
                                       'train' if i<2 else 'test',size,stride)
                    results.append({'side':'sidewall2',**row})
                    tell(f"  => {row['split']}: {row['patch_count']} patches")
                except Exception as exc:
                    errors.append(f'sidewall2 image {i+1}: {exc}'); tell(f'[FAIL] {errors[-1]}')
                finally: shutil.rmtree(scratch,ignore_errors=True)
        for side in ('tread','innerwall','bead'):
            if side not in sides: continue
            for i,img in enumerate(image_map[side]):
                tell(f'[{side} {i+1}/3] {img.name}')
                if i not in anchors:
                    errors.append(f'{side} image {i+1}: Sidewall1 anchor unavailable')
                    tell(f'[SKIP] {errors[-1]}');continue
                scratch=temp_root/side/f'img{i+1}'
                try:
                    result=acm.crop_resize_offset_image(img,scratch,side=side,
                        calibration_json_path=calibrations[side],r_anchor=anchors[i],
                        resize_width=None,resize_height=None,clear_output=True,allow_wrap=True)
                    row=_write_patches(result.raw_crop_path,out,side,i,img,
                                       'train' if i<2 else 'test',size,stride)
                    results.append({'side':side,**row})
                    tell(f"  => {row['split']}: {row['patch_count']} patches")
                except Exception as exc:
                    errors.append(f'{side} image {i+1}: {exc}'); tell(f'[FAIL] {errors[-1]}')
                finally: shutil.rmtree(scratch,ignore_errors=True)
    finally:
        shutil.rmtree(temp_root,ignore_errors=True)
    summary={'status':'success' if not errors else 'completed_with_failures',
             'input_root':str(src),'output_root':str(out),'sides':sides,
             'patch_size':size,'patch_stride':stride,'train_images_per_side':2,
             'test_images_per_side':1,'pairing':'sorted_index','items':results,
             'errors':errors,'total_patches':sum(r['patch_count'] for r in results)}
    (out/'subpatch_dataset_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
