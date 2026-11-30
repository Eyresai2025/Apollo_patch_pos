import json
import tempfile
import unittest
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from laser_service import create_display_cache, check_recipe, make_result_previews
from laser_pipeline import crop_paths

class TestApolloService(unittest.TestCase):
    def test_native_display_cache(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); cfg={'_paths':{'input_reflectance':root/'raw.png','output_dir':root}}
            p,_=crop_paths(cfg); p.parent.mkdir(); original=np.arange(150,dtype=np.uint16).reshape(15,10)*200
            self.assertTrue(cv2.imwrite(str(p),original)); create_display_cache(cfg)
            out=np.load(root/'display.npy',mmap_mode='r'); self.assertEqual(out.shape,original.shape); self.assertEqual(out.dtype,np.uint8)
            self.assertTrue(np.array_equal(cv2.imread(str(p),cv2.IMREAD_UNCHANGED),original))
            del out
    def test_v2_guard(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'recipe.json'; cfg={'_paths':{'crop_recipe':f}}
            f.write_text(json.dumps({'schema':'sidewall1_new_2'}))
            with self.assertRaisesRegex(ValueError,'V2'):check_recipe(cfg)
            f.write_text(json.dumps({'model':'SKU_008_sidewall1_FAST_R'}));check_recipe(cfg)
    def test_preview_bounded(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); d=root/'measurements'/'defect_000';d.mkdir(parents=True)
            cv2.imwrite(str(d/'defect_zoom_preview.png'),np.zeros((2000,500,3),np.uint8))
            make_result_previews({'_paths':{'output_dir':root}})
            self.assertLessEqual(max(cv2.imread(str(root/'ui_previews'/'defect_000_defect_zoom_preview.jpg')).shape[:2]),1600)
