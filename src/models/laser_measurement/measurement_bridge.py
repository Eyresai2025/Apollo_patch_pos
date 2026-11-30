"""Run the supplied measurement file with per-capture paths, without editing it.

The supplied 6,049-line script is a top-level program, not a callable library.
This bridge patches only file-level configuration assignments and the absent
mask helper import, preserving the original measurement functions and their
algorithms. Run as its own process because the original loads large arrays.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import traceback
from pathlib import Path


def build_patched_tree(source_file: Path, settings: dict) -> ast.Module:
    source = source_file.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(source_file))
    injected = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in settings:
                    node.value = ast.copy_location(ast.Constant(value=settings[target.id]), node.value)
                    injected.add(target.id)
                    break
    missing = set(settings) - injected
    if missing:
        raise RuntimeError(f"Original measurement script no longer declares: {sorted(missing)}")
    # Original file calls importlib.import_module('3d_63sec'), which was not
    # included with the supplied scripts. Redirect to the explicitly verified
    # three-function adapter instead of guessing how that missing module works.
    class AdapterSwap(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module" and
                isinstance(node.func.value, ast.Name) and node.func.value.id == "importlib" and
                len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and
                node.args[0].value == "3d_63sec"):
                node.args[0] = ast.copy_location(ast.Constant(value="laser_mask_compat"), node.args[0])
            return node
    tree = AdapterSwap().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    src = Path(job["original_measurement_script"]).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    settings = job["settings"]
    tree = build_patched_tree(src, settings)
    # Force original PLY row-origin into the cropped image's row zero.
    # The original script uses y_max in every physical-point -> image-row map.
    # For sparse cropped PLYs, max(actual PLY y) may skip the first image row.
    origin = float(job["cropped_ply_y_origin_um"])
    replacement_count = 0
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "y_max":
                node.value = ast.copy_location(ast.Constant(value=origin), node.value)
                replacement_count += 1
    if replacement_count != 1:
        raise RuntimeError("Cannot safely inject cropped PLY Y origin")
    ast.fix_missing_locations(tree)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    namespace = {"__name__": "__main__", "__file__": str(src), "__package__": None}
    print(f"Using original measurement functions from: {src}", flush=True)
    print(f"Exact cropped PLY Y origin (um): {origin}", flush=True)
    try:
        exec(compile(tree, str(src), "exec"), namespace)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
