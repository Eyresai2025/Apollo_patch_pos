import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolo_segmentation import (
    _tile_starts,
    _load_reflectance_crop,
    merge_tile_duplicates,
    refine_instance_mask,
    run_yolo_segmentation,
)
from laser_mask_compat import load_defect_mask_full_image


class TestYoloSegmentation(unittest.TestCase):
    def test_reflectance_loader_accepts_replicated_multichannel_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gray = np.arange(40 * 50, dtype=np.uint16).reshape(40, 50)
            for channels in (3, 4):
                path = root / f"crop_{channels}ch.png"
                stacked = np.repeat(gray[:, :, None], channels, axis=2)
                if channels == 4:
                    stacked[:, :, 3] = 65535  # opaque alpha; ignored by loader
                self.assertTrue(cv2.imwrite(str(path), stacked))
                loaded = _load_reflectance_crop(path)
                self.assertEqual(loaded.shape, gray.shape)
                self.assertEqual(loaded.dtype, gray.dtype)
                np.testing.assert_array_equal(loaded, gray)

    def test_reflectance_loader_accepts_true_bgr_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop_bgr.png"
            bgr = np.zeros((24, 32, 3), dtype=np.uint16)
            bgr[:, :, 0] = 1000
            bgr[:, :, 1] = 2000
            bgr[:, :, 2] = 3000
            self.assertTrue(cv2.imwrite(str(path), bgr))
            loaded = _load_reflectance_crop(path)
            self.assertEqual(loaded.shape, bgr.shape)
            self.assertEqual(loaded.dtype, bgr.dtype)

    def test_tile_starts_cover_full_dimension_with_overlap(self):
        starts = _tile_starts(1600, 640, 0.20)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + 640, 1600)
        self.assertTrue(all(b > a for a, b in zip(starts, starts[1:])))
        self.assertTrue(all(b - a <= 512 for a, b in zip(starts, starts[1:])))
        # Near-final edges still retain the configured overlap instead of a gap.
        edge_case = _tile_starts(1281, 640, 0.20)
        self.assertEqual(edge_case[-1] + 640, 1281)
        self.assertTrue(all(b - a <= 512 for a, b in zip(edge_case, edge_case[1:])))

    def test_duplicate_masks_from_adjacent_tiles_are_merged(self):
        a = {
            'x0': 10, 'y0': 20, 'mask': np.ones((10, 12), dtype=bool),
            'confidence': 0.8, 'class_id': 0, 'class_name': 'defect', 'tile_ids': {0},
        }
        b = {
            'x0': 10, 'y0': 20, 'mask': np.ones((10, 12), dtype=bool),
            'confidence': 0.9, 'class_id': 0, 'class_name': 'defect', 'tile_ids': {1},
        }
        merged = merge_tile_duplicates([a, b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(int(merged[0]['mask'].sum()), 120)
        self.assertEqual(merged[0]['confidence'], 0.9)

    def test_same_tile_instances_are_not_merged(self):
        a = {
            'x0': 10, 'y0': 20, 'mask': np.ones((10, 12), dtype=bool),
            'confidence': 0.8, 'class_id': 0, 'class_name': 'defect', 'tile_ids': {0},
        }
        b = dict(a)
        b['mask'] = a['mask'].copy()
        merged = merge_tile_duplicates([a, b])
        self.assertEqual(len(merged), 2)

    def test_refinement_disabled_preserves_mask_exactly(self):
        mask = np.zeros((40, 50), dtype=bool)
        mask[5:20, 8:30] = True
        refined, info = refine_instance_mask(mask, {'enabled': False})
        np.testing.assert_array_equal(refined, mask)
        self.assertFalse(info['applied'])

    def test_fake_yolo_pipeline_writes_measurement_compatible_json(self):
        class FakeBoxes:
            def __init__(self):
                self.conf = np.array([0.91], dtype=np.float32)
                self.cls = np.array([0], dtype=np.float32)
                self.xyxy = np.array([[100, 0, 140, 40]], dtype=np.float32)
            def __len__(self):
                return 1

        class FakeMasks:
            def __init__(self, data):
                self.data = data
                self.xy = None

        class FakeResult:
            def __init__(self, data):
                self.boxes = FakeBoxes()
                self.masks = FakeMasks(data)

        class FakeYOLO:
            def __init__(self, weights):
                self.names = {0: 'surface_defect'}
                self.task = 'segment'
                self.calls = 0
            def predict(self, **kwargs):
                tile = kwargs['source']
                h, w = tile.shape[:2]
                mask = np.zeros((1, h, w), dtype=np.float32)
                # The same global defect appears in two overlapping tiles:
                # first tile starts at y=0, second at y=576.
                local_y = 700 if self.calls == 0 else 124
                mask[0, local_y:local_y+40, 100:140] = 1.0
                self.calls += 1
                return [FakeResult(mask)]

        fake_module = types.SimpleNamespace(YOLO=FakeYOLO)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / 'crop.png'
            weights = root / 'weights.pt'
            cv2.imwrite(str(image_path), np.full((1600, 300), 12000, dtype=np.uint16))
            weights.write_bytes(b'fake weights')
            settings = {
                'model_path': str(weights), 'confidence': 0.25, 'nms_iou': 0.5,
                'imgsz': 640, 'tile_width': 640, 'tile_height': 1024,
                'tile_overlap': 0.4, 'max_det': 20, 'mask_threshold': 0.5,
                'min_mask_area_px': 10, 'merge_mask_iou': 0.45,
                'merge_mask_containment': 0.8, 'refinement': {'enabled': False},
            }
            with patch.dict(sys.modules, {'ultralytics': fake_module}):
                stats_paths = run_yolo_segmentation(image_path, root / 'out', settings)
            self.assertEqual(len(stats_paths), 1)
            stats = json.loads(stats_paths[0].read_text())
            self.assertEqual(stats['coordinate_space'], 'cropped_original_pixels')
            self.assertEqual(stats['source'], 'yolo_segmentation')
            self.assertEqual(stats['image_shape'], [1600, 300])
            self.assertEqual(stats['class_name'], 'surface_defect')
            mask, loaded_stats = load_defect_mask_full_image(stats_paths[0], (1600, 300))
            self.assertEqual(mask.shape, (1600, 300))
            self.assertEqual(int(np.count_nonzero(mask)), 40 * 40)
            self.assertEqual(loaded_stats['bbox_xyxy'], [100, 700, 140, 740])


if __name__ == '__main__':
    unittest.main()
