"""train for ALL sides (or a subset: python main_train.py tread bead)."""
import sys
from core.stages import all_main

if __name__ == "__main__":
    sys.exit(all_main("train"))
