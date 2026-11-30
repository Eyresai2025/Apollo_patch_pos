"""train -- innerwall only.   Usage: python innerwall_train.py [--sku sku4] [--force]"""
import sys
from core.stages import side_main

if __name__ == "__main__":
    sys.exit(side_main("train", "innerwall"))
