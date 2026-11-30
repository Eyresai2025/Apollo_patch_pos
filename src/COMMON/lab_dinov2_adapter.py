"""Configure and run AI-team DINOv2 V10 against a saved Apollo Lab capture.

No camera or PLC calls. This module is intentionally lab-only.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
import tempfile
import shutil
from pathlib import Path

from .lab_camera_cycle import OFFSET_SIDES

ENGINE = Path(__file__).resolve().parent / 'lab_dinov2_v10'
TEMPLATE = ENGINE / 'v10_template.json'


def _first_existing(*paths):
    return next((p for p in paths if p.is_file()), paths[0])


def _assets(media_root: Path, sku: str, side: str):
    train = media_root / 'training' / sku / side
    thresh = media_root / 'feature_threshold' / sku / side
    base = media_root / 'DINOv2' / sku / side
    training_side = 'inner' if side == 'innerwall' else side
    bank = _first_existing(
        train / 'version_2' / f'{sku}_{training_side}_dinov2_memory_bank.pt',
        train / 'version_2' / f'{sku}_{side}_dinov2_memory_bank.pt',
        train / 'version_2' / 'dinov2_memory_bank_full.pt',
        train / 'version_2' / 'dinov2_memory_bank_full.pth',
        train / 'dinov2_memory_bank_full.pt',
        base / 'dinov2_memory_bank_full.pt')
    threshold = _first_existing(
        thresh / 'version_2' / 'threshold_kfold.json',
        thresh / 'version_2' / 'kfold_calibration' / 'threshold_kfold.json',
        thresh / 'threshold_kfold.json',
        base / 'threshold_kfold.json')
    csv = _first_existing(
        thresh / 'version_2' / 'good_kfold_components.csv',
        thresh / 'version_2' / 'kfold_calibration' / 'good_kfold_components.csv',
        thresh / 'good_kfold_components.csv',
        base / 'good_kfold_components.csv')
    return bank, threshold, csv


def _r_assets(media_root: Path, sku: str, side: str):
    root = media_root / 'R_Recipe' / sku
    template = _first_existing(
        media_root / 'template_extractor' / sku / side / f'{sku}_{side}_template.png',
        root / side / f'{sku}_{side}_R_template.png',
        media_root / 'template_extractor' / sku / side / 'roi.png',
        root / side / 'roi.png',
        root / 'roi.png')
    recipe = _first_existing(
        root / side / f'{sku}_{side}_fast_recipe.json',
        root / f'{sku}_{side}_fast_recipe.json',
        root / 'SIDEWALL1_FAST_R_recipe.json' if side == 'sidewall1' else root / side / 'sidewall2_recipe.json',
        root / f'{side}_recipe.json',
        root / side / f'{side}_recipe.json',
        root / side / 'SIDEWALL_TAUGHT_FROM_TILED_recipe.json',
        root / 'SIDEWALL_TAUGHT_FROM_TILED_recipe.json',
        media_root / 'template_extractor' / sku / side / 'SIDEWALL_TAUGHT_FROM_TILED_recipe.json')
    return template, recipe


def build_v10_config(media_root, sku, image_map, output_dir, *, save_config=True):
    media_root = Path(media_root).resolve()
    output_dir = Path(output_dir).resolve()
    template = json.loads(TEMPLATE.read_text(encoding='utf-8'))
    template['output_root'] = str(output_dir)
    template['max_parallel_workers'] = 1
    issues = []
    active = set(image_map)
    # Prefer sidewall1 when both are available to retain the established
    # five-side behavior; otherwise use the captured sidewall2 R anchor.
    reference_side = 'sidewall1' if 'sidewall1' in active else ('sidewall2' if 'sidewall2' in active else None)
    for job in template['jobs']:
        side = 'innerwall' if job['name'] == 'inner' else job['name']
        job['enabled'] = side in active
        if not job['enabled']:
            continue
        job['script'] = str((ENGINE / Path(job['script']).name).resolve())
        input_path = Path(image_map[side]).resolve()
        if not input_path.is_file():
            issues.append(f'{side}: image missing: {input_path}')
        if job['kind'] == 'sidewall':
            job['raw_input'] = str(input_path)
            template_path, recipe_path = _r_assets(media_root, sku, side)
            job['r_template'] = str(template_path)
            job['r_recipe_path'] = str(recipe_path)
            for label, path in [('R template', template_path), ('R recipe', recipe_path)]:
                if not path.is_file(): issues.append(f'{side}: {label} missing: {path}')
        else:
            if reference_side is None:
                issues.append(f'{side}: no Sidewall 1 or Sidewall 2 image available for R-reference')
            else:
                job['r_source_job'] = reference_side
                job['reference_sidewall_input'] = str(Path(image_map[reference_side]).resolve())
            job['target_input'] = str(input_path)
            cal = _first_existing(
                media_root / 'offset_calibration' / sku / side / f'{sku}_{side}_calibration.json',
                media_root / 'offset_calibration' / sku / side / 'calibration.json',
                media_root / 'offset_calibration' / sku / f'{sku}_{side}_calibration.json',
                media_root / 'offset_calibration' / sku / side / 'offset_calibration.json')
            job['calibration'] = str(cal)
            if not cal.is_file(): issues.append(f'{side}: offset calibration missing: {cal}')
        bank, threshold, csv = _assets(media_root, sku, side)
        for key,path in [('memory_bank',bank),('threshold',threshold),('good_components_csv',csv)]:
            job[key] = str(path)
            if not path.is_file(): issues.append(f'{side}: {key} missing: {path}')
    if not active: issues.append('No captured sides')
    if issues:
        raise FileNotFoundError('DINOv2 asset preflight failed:\n' + '\n'.join(issues))
    path = output_dir / 'apollo_v10_runtime_config.json'
    if save_config:
        output_dir.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(template,indent=2),encoding='utf-8')
    return path


def _short_working_dir():
    """Create a short, isolated workspace; keep V10 MAX_PATH protection intact."""
    candidates = [Path(tempfile.gettempdir())]
    if os.name == 'nt':
        drive = Path(os.environ.get('SystemDrive', 'C:') + os.sep)
        candidates.append(drive / 'ApolloDinoTemp')
    for parent in candidates:
        try:
            parent.mkdir(parents=True, exist_ok=True)
            if len(str(parent.resolve())) > 58:
                continue
            path = Path(tempfile.mkdtemp(prefix='dv_', dir=str(parent))).resolve()
            if len(str(path / 'out')) <= 90:
                return path
            shutil.rmtree(path, ignore_errors=True)
        except (OSError, PermissionError):
            continue
    raise RuntimeError('Unable to create a short DINOv2 temporary path; configure a writable, short Windows TEMP directory.')


def _rewrite_json_paths(folder: Path, source_root: Path, published_root: Path):
    """Keep result JSON path references valid after temporary files are moved."""
    source = str(source_root)
    target = str(published_root)
    def replace(value):
        if isinstance(value, str):
            return value.replace(source, target)
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace(item) for item in value]
        return value
    for filename in folder.rglob('*.json'):
        try:
            payload = json.loads(filename.read_text(encoding='utf-8'))
            filename.write_text(json.dumps(replace(payload), indent=2, ensure_ascii=False), encoding='utf-8')
        except (ValueError, UnicodeError):
            continue



def _stage_matched_lab_inputs(image_map, runtime_config, workspace, callback=None):
    """Adapt one Apollo capture cycle to V10's filename-stem pairing contract.

    The AI team's tread_offset_utils.build_matched_pairs() only matches images
    with identical stems. Apollo instead names its files sidewall2.png and
    tread.png. Create disposable same-stem file links under distinct side folders.
    Camera originals and the AI team's utilities are not modified.
    """
    enabled = [job for job in runtime_config.get('jobs', []) if job.get('enabled')]
    offset_jobs = [job for job in enabled if job.get('kind') == 'offset']
    if not offset_jobs:
        return

    stage_root = workspace / 'paired_inputs'  # Outside 'out': never published.
    staged = {}
    for side, source_name in image_map.items():
        source = Path(source_name).resolve()
        if not source.is_file():
            raise FileNotFoundError(f'Lab capture image missing: {source}')
        folder = stage_root / side
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / ('1' + source.suffix.lower())
        if not target.exists():
            try:
                os.link(str(source), str(target))  # Same-disk, zero-copy.
            except OSError:
                shutil.copy2(source, target)  # Different drives / permissions.
        staged[side] = target

    for job in enabled:
        side = 'innerwall' if job.get('name') == 'inner' else job.get('name')
        if job.get('kind') == 'sidewall':
            job['raw_input'] = str(staged[side])
        else:
            reference = job.get('r_source_job')
            if reference not in staged:
                raise ValueError(f'{side}: required R-reference image missing: {reference}')
            job['reference_sidewall_input'] = str(staged[reference])
            job['target_input'] = str(staged[side])
            if staged[reference].stem != staged[side].stem:
                raise RuntimeError(f'{side}: temporary image stems do not match')
            if callback:
                callback(f'[DINOv2] Paired {reference} and {side} as 1{staged[side].suffix} (capture originals unchanged)')


def run_dinov2_v10(media_root, sku, image_map, output_dir, callback=None):
    """Run V10 at a short path, publishing native results only after success.

    Camera acquisition, R-anchor selection, banks, thresholds and V10 scoring
    stay unchanged. A failed run retains its output/log in the short workspace
    (the log is also published under the normal Apollo LabOutput directory).
    """
    output_dir = Path(output_dir).resolve()
    start = time.perf_counter()
    work = _short_working_dir()
    temp_output = work / 'out'
    tail = []
    proc = None
    try:
        config_path = build_v10_config(media_root, sku, image_map, temp_output)
        # Fast Sidewall 2 detection reads Recipe.template_path, not the separate
        # r_template field used by tiled detection. Keep both paths consistent
        # with the locally validated template without altering the taught file.
        runtime_config = json.loads(config_path.read_text(encoding='utf-8'))
        for job in runtime_config.get('jobs', []):
            if not job.get('enabled') or job.get('name') != 'sidewall2':
                continue
            if str(job.get('r_detection_method', 'fast')).lower() != 'fast':
                continue
            preferred_template = Path(job['r_template']).resolve()
            original_recipe = Path(job['r_recipe_path']).resolve()
            if not preferred_template.is_file() or not original_recipe.is_file():
                raise FileNotFoundError('Sidewall 2 fast R template or recipe missing')
            recipe_payload = json.loads(original_recipe.read_text(encoding='utf-8'))
            old_template = recipe_payload.get('template_path', '')
            if str(Path(old_template).resolve()).casefold() != str(preferred_template).casefold():
                recipe_payload['template_path'] = str(preferred_template)
                runtime_recipe = temp_output / 'sidewall2_runtime_fast_recipe.json'
                runtime_recipe.write_text(json.dumps(recipe_payload, indent=2), encoding='utf-8')
                job['r_recipe_path'] = str(runtime_recipe)
                if callback:
                    callback('[DINOv2] Sidewall 2 fast R template aligned: '
                             f'{preferred_template.name} (original recipe unchanged)')
        _stage_matched_lab_inputs(image_map, runtime_config, work, callback)
        config_path.write_text(json.dumps(runtime_config, indent=2), encoding='utf-8')
        if callback:
            callback(f'[DINOv2] Temporary Windows-safe output root: {temp_output}')
        args = [sys.executable, '-u', str(ENGINE / 'maincycle_dinov2.py'), '--config', str(config_path)]
        env = dict(os.environ)
        env['PYTHONUNBUFFERED'] = '1'
        # Windows subprocesses otherwise inherit cp1252, which can crash V10
        # while printing Unicode worker errors. All child Python workers inherit these.
        env['PYTHONIOENCODING'] = 'utf-8:replace'
        env['PYTHONUTF8'] = '1'
        proc = subprocess.Popen(args, cwd=str(ENGINE), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, encoding='utf-8',
                                errors='replace', bufsize=1, env=env)
        with proc.stdout:
            for line in proc.stdout:
                message = line.rstrip()
                tail.append(message)
                if len(tail) > 160:
                    tail.pop(0)
                if callback:
                    callback('[DINOv2] ' + message)
        code = proc.wait()
        if code:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / 'apollo_dinov2_error.log').write_text('\n'.join(tail), encoding='utf-8')
            raise RuntimeError('DINOv2 runner failed (exit %d):\n%s\nTemporary workspace retained: %s' %
                               (code, '\n'.join(tail[-25:]), work))

        # Stage results in the destination; do not touch previously published
        # results until the new cycle has completed successfully.
        output_dir.mkdir(parents=True, exist_ok=True)
        # V10 creates one timestamped c_... directory under temp_output.
        published = []
        for child in temp_output.iterdir():
            if child.name == 'apollo_v10_runtime_config.json':
                continue
            dest = output_dir / child.name
            if dest.exists():
                raise FileExistsError(f'DINOv2 destination already exists: {dest}')
            if child.is_dir():
                shutil.copytree(child, dest)
                _rewrite_json_paths(dest, child, dest)
            else:
                shutil.copy2(child, dest)
            published.append(str(dest))
        if not published:
            raise RuntimeError(f'DINOv2 runner exited successfully but produced no outputs under {temp_output}')
        payload = {'algorithm': 'DINOv2 V10', 'result': 'COMPLETED',
                   'seconds': round(time.perf_counter() - start, 2),
                   'output_dir': str(output_dir), 'published': published,
                   'sides': list(image_map)}
        (output_dir / 'apollo_dinov2_run.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
        shutil.rmtree(work, ignore_errors=True)
        return payload
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if callback:
            callback(f'[DINOv2] Run failed; temporary files kept for diagnostics: {work}')
        raise
