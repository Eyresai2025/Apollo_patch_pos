"""inference -- sidewall1 only.   Usage: python sw1_inference.py --tyre-id 8260 [--sku sku4]"""
import sys
from core.stages import side_main

if __name__ == "__main__":
    sys.exit(side_main("inference", "sidewall1"))
