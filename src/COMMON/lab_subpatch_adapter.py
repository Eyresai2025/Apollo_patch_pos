"""Apollo Lab SubPatch V3 bridge. Runs AI-team scripts in a separate process."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

ALL_SIDES = ('sidewall1','sidewall2','tread','innerwall','bead')
OFFSET_SIDES = ('tread','innerwall','bead')

def _first(candidates, label, missing):
    for p in candidates:
        if p.is_file():
            return p.resolve()
    missing.append(f'{label}: expected one of: ' + ' | '.join(map(str,candidates)))
    return None

def _log(cb, message):
    if cb: cb('[SUBPATCH] '+message)

def _asset_candidates(media, sku, side):
    return [media/'training'/sku/side/'version_3'/'model_finegrained.pth',
            media/'training'/sku/side/'version3_subpatch'/'model_finegrained.pth']

def _threshold_candidates(media, sku, side):
    return [media/'feature_threshold'/sku/side/'version_3'/'thresholds.json',
            media/'feature_threshold'/sku/side/'version3_subpatch'/'thresholds.json']

def _calibration_candidates(media, sku, side):
    return [media/'offset_calibration'/sku/side/f'{sku}_{side}_calibration.json',
            media/'offset_calibration'/sku/side/f'{side}_calibration.json',
            media/'offset_calibration'/sku/f'{sku}_{side}_calibration.json']

def resolve_subpatch_assets(media_root, sku, image_map):
    media = Path(media_root).resolve()
    sides = [s for s in ALL_SIDES if s in image_map]
    if not sides: raise ValueError('No supported sides found in captured images')
    missing = []
    if not any(s in sides for s in ('sidewall1', 'sidewall2')):
        missing.append('An R-reference sidewall image (sidewall1 or sidewall2) is required by the crop pipeline')
    models={}; thresholds={}; calibration={}
    for side in sides:
        models[side]=_first(_asset_candidates(media,sku,side), f'{side} trained bank',missing)
        thresholds[side]=_first(_threshold_candidates(media,sku,side),f'{side} threshold JSON',missing)
    if 'sidewall1' in sides:
        sw1_template=_first([media/'template_extractor'/sku/'sidewall1'/'roi.png',
                             media/'R_Recipe'/sku/'sidewall1'/'roi.png',
                             media/'R_Recipe'/sku/'roi.png'], 'sidewall1 ROI template',missing)
        sw1_recipe=_first([media/'R_Recipe'/sku/'SIDEWALL1_FAST_R_recipe.json',
                           media/'R_Recipe'/sku/'sidewall1_recipe.json',
                           media/'R_Recipe'/sku/'SIDEWALL_TAUGHT_FROM_TILED_recipe.json',
                           media/'R_Recipe'/sku/'sidewall1'/'sidewall1_recipe.json'], 'sidewall1 fast R recipe',missing)
    else: sw1_template=sw1_recipe=None
    if 'sidewall2' in sides:
        # The Sidewall 2 teaching utility saves SKU-named files, not just roi.png.
        # Prefer those exact output filenames while retaining legacy paths.
        sw2_template=_first([
            media/'template_extractor'/sku/'sidewall2'/f'{sku}_sidewall2_template.png',
            media/'R_Recipe'/sku/'sidewall2'/f'{sku}_sidewall2_R_template.png',
            media/'template_extractor'/sku/'sidewall2'/'roi.png',
            media/'R_Recipe'/sku/'sidewall2'/'roi.png',
        ], 'sidewall2 ROI template',missing)
        sw2_recipe=_first([
            media/'R_Recipe'/sku/'sidewall2'/f'{sku}_sidewall2_fast_recipe.json',
            media/'R_Recipe'/sku/f'{sku}_sidewall2_fast_recipe.json',
            media/'R_Recipe'/sku/'sidewall2_recipe.json',
            media/'R_Recipe'/sku/'sidewall2'/'sidewall2_recipe.json',
        ], 'sidewall2 fast R recipe',missing)
    else: sw2_template=sw2_recipe=None
    for side in sides:
        if side in OFFSET_SIDES:
            calibration[side]=_first(_calibration_candidates(media,sku,side),f'{side} offset calibration',missing)
    for side in sides:
        if not Path(image_map[side]).is_file():missing.append(f'{side} capture image: {image_map[side]}')
    if missing:raise FileNotFoundError('SubPatch V3 preflight failed:\n'+'\n'.join(' - '+m for m in missing))
    return {'sides':sides,'models':models,'thresholds':thresholds,'calibration':calibration,
            'sw1_template':sw1_template,'sw1_recipe':sw1_recipe,
            'sw2_template':sw2_template,'sw2_recipe':sw2_recipe}

def run_subpatch_v3(media_root, sku, image_map, output_dir, progress_callback=None):
    """Run original SubPatch pipeline, retaining ONLY final stitched images.

    All intermediate crops, raw staging copies, 448px patches, heatmaps,
    CSVs, temporary model overlays, and command logs are held in a temporary
    workspace and are removed automatically. The final outputs are published
    only after every requested side finishes successfully.

    If inference fails, a diagnostic log is kept under SubPatch/ so failures
    remain debuggable; previously published final images are not overwritten.
    """
    media = Path(media_root).resolve()
    out = Path(output_dir).resolve()
    assets = resolve_subpatch_assets(media, sku, image_map)
    team_dir = Path(__file__).resolve().parent / 'lab_subpatch_team'
    script = team_dir / 'main.py'
    if not script.is_file():
        raise FileNotFoundError(f'AI-team SubPatch main script missing: {script}')

    out.parent.mkdir(parents=True, exist_ok=True)
    _log(progress_callback, 'SubPatch intermediates will be deleted after success; only _final will be kept.')
    # Keep the working files completely outside the persisted SubPatch folder.
    with tempfile.TemporaryDirectory(prefix='.subpatch_work_', dir=str(out.parent)) as tmp:
        work = Path(tmp)
        staging = work / 'capture_staging'
        staging.mkdir(parents=True, exist_ok=True)
        run_root = work / 'runs'
        for side in assets['sides']:
            shutil.copy2(str(image_map[side]), str(staging / f'{side}.png'))

        env = os.environ.copy()
        env.update({
            'APOLLO_SUBPATCH_R_SOURCE_SIDE': 'sidewall1' if 'sidewall1' in assets['sides'] else 'sidewall2',
            'APOLLO_SUBPATCH_MEDIA': str(media),
            'APOLLO_SUBPATCH_SKU': sku,
            'APOLLO_SUBPATCH_CAPTURE': str(staging),
            'APOLLO_SUBPATCH_OUTPUT': str(run_root),
            'APOLLO_SUBPATCH_SW1_TEMPLATE': str(assets['sw1_template'] or ''),
            'APOLLO_SUBPATCH_SW1_RECIPE': str(assets['sw1_recipe'] or ''),
            'APOLLO_SUBPATCH_SW2_TEMPLATE': str(assets['sw2_template'] or ''),
            'APOLLO_SUBPATCH_SW2_RECIPE': str(assets['sw2_recipe'] or ''),
        })
        for side, p in assets['calibration'].items():
            env['APOLLO_SUBPATCH_CAL_' + side.upper()] = str(p)

        canonical_ok = all(
            assets['models'][s] == _asset_candidates(media, sku, s)[0]
            and assets['thresholds'][s] == _threshold_candidates(media, sku, s)[0]
            for s in assets['sides']
        )
        if not canonical_ok:
            overlay = work / 'asset_view'
            for side in assets['sides']:
                for src, section, name in [
                    (assets['models'][side], 'training', 'model_finegrained.pth'),
                    (assets['thresholds'][side], 'feature_threshold', 'thresholds.json'),
                ]:
                    dst = overlay / section / sku / side / 'version_3' / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            env['APOLLO_SUBPATCH_MEDIA'] = str(overlay)

        command = [sys.executable, '-u', str(script), *assets['sides'],
                   '--tyre-folder', str(staging), '--sku', sku]
        _log(progress_callback, 'Executing SubPatch V3 with ' + ', '.join(assets['sides']))
        proc = subprocess.Popen(
            command, cwd=str(team_dir), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1,
        )
        lines = []
        try:
            for line in proc.stdout:
                line = line.rstrip('\r\n')
                lines.append(line)
                _log(progress_callback, line)
            rc = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise

        if rc != 0:
            out.mkdir(parents=True, exist_ok=True)
            log_path = out / 'apollo_subpatch_stdout.log'
            log_path.write_text('\n'.join(lines), encoding='utf-8')
            raise RuntimeError(
                f'SubPatch V3 failed (exit code {rc}); see {log_path}'
            )

        native_final = run_root / staging.name / '_final'
        if not native_final.is_dir():
            raise RuntimeError(f'SubPatch completed but _final output folder is missing: {native_final}')
        for side in assets['sides']:
            side_dir = native_final / side
            if not side_dir.is_dir() or not any(p.is_file() for p in side_dir.rglob('*')):
                raise RuntimeError(f'SubPatch finished but no final output image exists for {side}: {side_dir}')

        # Publish only after all requested sides are confirmed. Avoid touching
        # any unrelated model output, and preserve old _final on failed runs.
        out.mkdir(parents=True, exist_ok=True)
        pending = out / '_final_pending'
        if pending.exists():
            shutil.rmtree(pending)
        shutil.copytree(native_final, pending)
        final_dest = out / '_final'
        backup = out / '_final_previous'
        if backup.exists():
            shutil.rmtree(backup)
        if final_dest.exists():
            final_dest.rename(backup)
        try:
            pending.rename(final_dest)
        except Exception:
            if backup.exists() and not final_dest.exists():
                backup.rename(final_dest)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        # Remove artifacts from any older SubPatch layout ONLY in this cycle.
        for obsolete in ('capture_staging', 'runs', 'asset_view',
                         'apollo_subpatch_command.json', 'apollo_subpatch_run.json',
                         'apollo_subpatch_stdout.log'):
            path = out / obsolete
            if path.is_dir():
                shutil.rmtree(path)
            elif path.is_file():
                path.unlink()

    _log(progress_callback, f'SubPatch final images saved: {final_dest}')
    return {
        'sku': sku,
        'sides': assets['sides'],
        'status': 'COMPLETED',
        'output_dir': str(final_dest),
        'native_run_dir': str(final_dest),
        'final_dir': str(final_dest),
        'finished_at': datetime.now().isoformat(),
    }
