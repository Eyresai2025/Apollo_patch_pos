"""train -- tread only.   Usage: python tread_train.py [--sku sku4] [--force]"""
import sys
from core.stages import side_main

if __name__ == "__main__":
    sys.exit(side_main("train", "tread"))
