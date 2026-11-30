import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_mask_compat import load_defect_mask_full_image, to_uint8_display, draw_defect_overlay
from laser_pipeline import parse_ply_crop_comment, verify_crop_pair, output_paths
from measurement_bridge import build_patched_tree


class TestLaserPipeline(unittest.TestCase):
    def test_manual_polygon_mask_full_image(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'defect_000_stats.json'
            p.write_text(json.dumps({
                'coordinate_space': 'cropped_original_pixels',
                'image_shape': [30, 40], 'defect_id': 'defect_000',
                'polygon_xy': [[7, 8], [14, 8], [14, 15], [7, 15]]
            }))
            mask, stats = load_defect_mask_full_image(p, (30,40))
            self.assertEqual(mask.dtype, np.uint8)
            self.assertGreater(np.count_nonzero(mask), 20)
            self.assertEqual(stats['bbox_xyxy'], [7,8,15,16])
            self.assertEqual(mask[0,0],0)
            self.assertEqual(mask[10,10],255)

    def test_wrong_coordinate_space_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'defect_000_stats.json'
            p.write_text(json.dumps({'coordinate_space':'raw_full_pixels','polygon_xy': [[1,2],[5,2],[5,5]]}))
            with self.assertRaisesRegex(ValueError, 'coordinate_space'):
                load_defect_mask_full_image(p,(30,40))

    def test_16bit_display_not_measurement(self):
        a = np.arange(256, dtype=np.uint16).reshape((16,16)) * 200
        show = to_uint8_display(a)
        self.assertEqual(show.dtype, np.uint8)
        self.assertEqual(a.dtype, np.uint16)
        bgr = cv2.cvtColor(show, cv2.COLOR_GRAY2BGR)
        m = np.zeros(show.shape,dtype=np.uint8)
        m[3:10,5:13] = 255
        result = draw_defect_overlay(bgr,m)
        self.assertEqual(result.shape, (16,16,3))

    def test_read_header_origin_and_crop_image_shape(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            ply = root/'crop.ply'
            ply.write_bytes(b'ply\nformat binary_little_endian 1.0\ncomment cropped_png_roi 0 153 8 6\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
            im = root/'crop.png'
            cv2.imwrite(str(im), np.zeros((6,8), np.uint16))
            self.assertEqual(parse_ply_crop_comment(ply), {'x':0,'y':153,'width':8,'height':6})
            self.assertEqual(verify_crop_pair(im,ply)['y'],153)

    def test_bridge_compiles_unmodified_measurement_algorithms(self):
        settings = {
            'PLY_PATH':'example.ply', 'REFLECTANCE_PATH':'example.png',
            'KNOWN_REFERENCE_MM':6.0, 'SHOW_XZ_WINDOWS':False,
            'AUTO_INFER_X_OFFSET_FROM_REFLECTANCE':True,
        }
        tree = build_patched_tree(ROOT/'measurement_subpixel_refined_sidewall1.py',settings)
        compile(tree, str(ROOT/'measurement_subpixel_refined_sidewall1.py'),'exec')
        self.assertGreater(len(tree.body), 150)

    def test_expected_result_artifacts(self):
        d = output_paths(Path('results'))
        self.assertIn('MEASUREMENT_SUMMARY_JSON_OUT',d)
        self.assertIn('SUBPIXEL_X_ROW_CSV_OUT',d)
        self.assertIn('OUT_PLY',d)


if __name__ == '__main__':
    unittest.main()
