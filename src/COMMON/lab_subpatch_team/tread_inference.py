"""inference -- tread only.   Usage: python tread_inference.py --tyre-id 8260 [--sku sku4]"""
import sys
from core.stages import side_main

if __name__ == "__main__":
    sys.exit(side_main("inference", "tread"))
