"""Execute AI team threshold calculation with Apollo paths without modifying model logic."""
import argparse
from pathlib import Path
import config as cfg


def main():
    parser = argparse.ArgumentParser()
    for key in ('sku','side','patches','model','json','csv'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--percentile', required=True, type=float)
    a = parser.parse_args()
    if not (0 < a.percentile <= 100):
        parser.error('Percentile must be (0,100]')
    patches, model_path = Path(a.patches), Path(a.model)
    if not patches.is_dir() or not model_path.is_file():
        raise FileNotFoundError(f'Missing patches or bank: {patches} / {model_path}')
    cfg.DEFAULT_PERCENTILE = a.percentile
    cfg.PERCENTILE_BY_COLUMN = {}
    cfg.PERCENTILE_BY_ROW = {}
    from core.patchcore import PatchCoreModel, load_memory_bank
    from core.thresholds import compute_thresholds
    model = PatchCoreModel()
    bank, meta = load_memory_bank(model_path, model)
    payload = compute_thresholds(model, bank, meta, sku=a.sku, side=a.side,
                                  threshold_folder=patches,
                                  json_path=Path(a.json), csv_path=Path(a.csv))
    if not payload.get('total_good_patches'):
        raise ValueError('No valid good patches for threshold computation')
    print(f'V3 completed: {a.side} percentile={a.percentile} patches={payload["total_good_patches"]}', flush=True)

if __name__ == '__main__':
    main()
