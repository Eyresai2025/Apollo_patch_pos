# -*- coding: utf-8 -*-
"""
ONE MAIN PROGRAM -> CALLS SEPARATE SIDEWALL1 / SIDEWALL2 MODULES
================================================================

Folder:
    new_main.py
    sidewall1_new.py
    sidewall2_fast_io.py

Run ONLY:
    python new_main.py

Important:
- Sidewall1 detection/crop logic stays inside sidewall1_new.py
- Sidewall2 detection/crop logic stays inside sidewall2_fast_io.py
- If you change Sidewall1 logic, edit only sidewall1_new.py
- If you change Sidewall2 logic, edit only sidewall2_fast_io.py
- This main imports those files and calls their existing functions.
- Sidewall1 + Sidewall2 image N start together using multiprocessing.Barrier.
- The next image pair starts only after BOTH sides finish.
- Combined cycle time is the actual parallel pair wall time.
"""

from pathlib import Path
from multiprocessing import Process, Queue, Barrier, freeze_support
import importlib.util
import sys
import traceback


# ============================================================
# 1. SIDEWALL PYTHON FILES
# ============================================================
# Keep these files beside this main file, or give full paths.
SIDEWALL1_CODE_FILE = "sidewall1_new.py"
SIDEWALL2_CODE_FILE = "sidewall2_fast_io.py"


# ============================================================
# 2. MAIN PATH CONFIGURATION
# ============================================================
# Change these when SKU/folders change.

# ----------------------------
# SIDEWALL1
# ----------------------------
SIDEWALL1_TEMPLATE_IMAGE = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall1\sku_002_ROI\SKU_002_sidewall1_template.png"
SIDEWALL1_INPUT_DIR = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall1"
SIDEWALL1_OUTPUT_DIR = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall1\output"
SIDEWALL1_RECIPE_JSON = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall1\sku_002_recipe\SKU_002_sidewall1_fast_recipe.json"

# ----------------------------
# SIDEWALL2
# ----------------------------
SIDEWALL2_TEMPLATE_IMAGE = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall2\sku_002_ROI\SKU_002_sidewall2_template.png"
SIDEWALL2_INPUT_DIR = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall2"
SIDEWALL2_OUTPUT_DIR = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall2\output"
SIDEWALL2_RECIPE_JSON = r"C:\ApolLo_R_Detection\SKU_002\Main\sidewall2\sku_002_recipe\SKU_002_sidewall2_fast_recipe.json"

REQUIRE_EQUAL_IMAGE_COUNTS = True

# Console verification only.
PARALLEL_START_VERIFY_MS = 100.0


# ============================================================
# 3. MODULE LOADING
# ============================================================
def _resolve_code_file(code_file: str) -> Path:
    path = Path(code_file)

    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Python module not found:\n{path}"
        )

    return path


def _load_module(module_name: str, file_path: Path):
    """
    Import the real Sidewall .py file.

    Because this is a real physical module file, Numba cache=True works
    normally. Nothing is embedded into this main program.
    """
    spec = importlib.util.spec_from_file_location(
        module_name,
        str(file_path),
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not create module spec for:\n{file_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


# ============================================================
# 4. CONFIGURE ONE ORIGINAL SIDEWALL PIPELINE
# ============================================================
def _configure_pipeline(
    module,
    template_image,
    input_dir,
    output_dir,
    recipe_json,
):
    """
    Configure the imported Sidewall module and prepare its recipe/template cache.

    This does NOT replace its detection logic.
    The actual image processing still calls that module's original:
        process_image(...)
    """

    # Main-controlled paths.
    module.TEMPLATE_IMAGE = str(template_image)
    module.INPUT_DIR = str(input_dir)
    module.OUTPUT_DIR = str(output_dir)
    module.RECIPE_JSON = str(recipe_json)

    recipe_path = Path(module.RECIPE_JSON)
    input_path = Path(module.INPUT_DIR)
    output_path = Path(module.OUTPUT_DIR)

    if not recipe_path.exists():
        raise FileNotFoundError(
            f"Recipe not found:\n{recipe_path}"
        )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input directory not found:\n{input_path}"
        )

    # ORIGINAL SIDEWALL FUNCTIONS.
    recipe = module.load_recipe(recipe_path)

    template_path = module.resolve_template_path(
        recipe,
        recipe_path,
    )

    template = module.read_gray(template_path)

    # Both current Sidewall modules use this output helper.
    module._prepare_sidewall1_style_output(output_path)

    # ORIGINAL template-cache function.
    template_cache = module.build_template_cache(
        template,
        module.TEMPLATE_SCALES,
    )

    # Preserve original fast PNG / Numba initialization.
    if module._fast_png_active():
        module._fast_png_warmup()

    # Preserve the same partial-decode setup used in each original main().
    if module.PARTIAL_DECODE:
        module._MAX_DECODE_ROWS = int(
            2 * recipe["_one_rev_height"]
            + template.shape[0]
            + module.PARTIAL_DECODE_MARGIN_ROWS
        )
    else:
        module._MAX_DECODE_ROWS = None

    return {
        "recipe": recipe,
        "template_cache": template_cache,
        "output_dir": output_path,
        "template_path": template_path,
    }


# ============================================================
# 4A. TIMING INSTRUMENTATION
# ============================================================
def _install_timing_instrumentation(module):
    """
    Add timing measurement around existing Sidewall functions WITHOUT changing
    their detection/cropping/resize behavior.

    Timed stages:
      - resize operation
      - original crop save queue call
      - resized crop save queue call

    The original functions are still called exactly as before.
    """
    import time

    module._MAIN_TIMING = {
        "resize_time": 0.0,
        "original_save_queue_time": 0.0,
        "resized_save_queue_time": 0.0,
    }

    # --------------------------------------------------------
    # Wrap resize_crop_for_output(), if present.
    # --------------------------------------------------------
    if (
        hasattr(module, "resize_crop_for_output")
        and not getattr(module, "_MAIN_RESIZE_TIMING_WRAPPED", False)
    ):
        _original_resize = module.resize_crop_for_output

        def _timed_resize_crop_for_output(*args, **kwargs):
            t0 = time.perf_counter()
            result = _original_resize(*args, **kwargs)
            module._MAIN_TIMING["resize_time"] += (
                time.perf_counter() - t0
            )
            return result

        module.resize_crop_for_output = _timed_resize_crop_for_output
        module._MAIN_RESIZE_TIMING_WRAPPED = True

    # --------------------------------------------------------
    # Wrap _save_crop_png_fast().
    # We do not change its save behavior. We only time how long
    # the call takes before it returns/queues the write.
    # --------------------------------------------------------
    if (
        hasattr(module, "_save_crop_png_fast")
        and not getattr(module, "_MAIN_SAVE_TIMING_WRAPPED", False)
    ):
        _original_save = module._save_crop_png_fast

        def _timed_save_crop_png_fast(path, image):
            t0 = time.perf_counter()
            result = _original_save(path, image)
            elapsed = time.perf_counter() - t0

            p = Path(path)
            resized_folder_name = str(
                getattr(
                    module,
                    "RESIZED_OUTPUT_FOLDER",
                    "Resized_Images",
                )
            )

            if p.parent.name.lower() == resized_folder_name.lower():
                module._MAIN_TIMING["resized_save_queue_time"] += elapsed
            else:
                module._MAIN_TIMING["original_save_queue_time"] += elapsed

            return result

        module._save_crop_png_fast = _timed_save_crop_png_fast
        module._MAIN_SAVE_TIMING_WRAPPED = True


def _reset_module_timing(module):
    if hasattr(module, "_MAIN_TIMING"):
        module._MAIN_TIMING["resize_time"] = 0.0
        module._MAIN_TIMING["original_save_queue_time"] = 0.0
        module._MAIN_TIMING["resized_save_queue_time"] = 0.0


# ============================================================
# 5. ONE PERSISTENT WORKER PER SIDE
# ============================================================
def _side_worker(
    side_name,
    module_name,
    code_file,
    template_image,
    input_dir,
    output_dir,
    recipe_json,
    task_queue,
    result_queue,
    cycle_barrier,
):
    """
    Each side runs in its own OS process.

    The module is imported ONCE.
    Recipe/template/cache are initialized ONCE.
    For each tyre cycle:
        wait for paired image
        wait at shared Barrier
        run original module.process_image()
        flush async PNG
        report timing back to main
    """

    try:
        import time

        module = _load_module(
            module_name,
            Path(code_file),
        )

        state = _configure_pipeline(
            module,
            template_image,
            input_dir,
            output_dir,
            recipe_json,
        )

        # Timing only. Original Sidewall logic remains unchanged.
        _install_timing_instrumentation(module)

        result_queue.put({
            "type": "ready",
            "side": side_name,
            "ok": True,
            "template": str(state["template_path"]),
        })

        while True:
            task = task_queue.get()

            if task is None:
                break

            cycle_index = int(task["cycle_index"])
            total_cycles = int(task["total_cycles"])
            image_path = Path(task["image_path"])

            # SW1, SW2 and main reach this same barrier.
            # Releasing the barrier starts both sides together.
            cycle_barrier.wait()

            _reset_module_timing(module)

            side_start = time.perf_counter()

            # ====================================================
            # ORIGINAL SIDEWALL DETECTION/CROP FUNCTION
            # ====================================================
            process_start = time.perf_counter()

            ok = module.process_image(
                image_path,
                state["template_cache"],
                state["recipe"],
                state["output_dir"],
                image_index=cycle_index,
                total_images=total_cycles,
            )

            process_end = time.perf_counter()
            process_image_time = process_end - process_start

            # Keep the existing behavior: both queued PNG files must
            # finish before this side is marked complete.
            flush_start = time.perf_counter()
            module.flush_async_png_saves()
            flush_end = time.perf_counter()

            png_flush_wait_time = flush_end - flush_start
            side_end = flush_end

            timing = dict(
                getattr(module, "_MAIN_TIMING", {})
            )

            result_queue.put({
                "type": "cycle",
                "side": side_name,
                "cycle_index": cycle_index,
                "image": image_path.name,
                "ok": bool(ok),
                "start": float(side_start),
                "end": float(side_end),
                "elapsed": float(side_end - side_start),

                # Extra timing information only.
                "process_image_time": float(process_image_time),
                "resize_time": float(
                    timing.get("resize_time", 0.0)
                ),
                "original_save_queue_time": float(
                    timing.get("original_save_queue_time", 0.0)
                ),
                "resized_save_queue_time": float(
                    timing.get("resized_save_queue_time", 0.0)
                ),
                "png_flush_wait_time": float(
                    png_flush_wait_time
                ),
            })

        try:
            module.flush_async_png_saves()
        except Exception:
            pass

        result_queue.put({
            "type": "stopped",
            "side": side_name,
            "ok": True,
        })

    except BaseException:
        result_queue.put({
            "type": "fatal",
            "side": side_name,
            "ok": False,
            "traceback": traceback.format_exc(),
        })


# ============================================================
# 6. INPUT IMAGE LIST
# ============================================================
def _list_input_images(
    input_dir,
    template_path,
    output_dir,
):
    extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }

    input_dir = Path(input_dir)
    template_path = Path(template_path)
    output_dir = Path(output_dir)

    images = []

    for p in input_dir.iterdir():
        if not p.is_file():
            continue

        if p.suffix.lower() not in extensions:
            continue

        try:
            if p.resolve() == template_path.resolve():
                continue
        except Exception:
            pass

        if (
            "_ROI_CROPPED" in p.stem
            or "_R_CROPPED" in p.stem
            or "_ROI_DEBUG" in p.stem
            or "_ROI_FAILED_DEBUG" in p.stem
        ):
            continue

        images.append(p)

    images.sort()
    return images


# ============================================================
# 7. RESULT HELPERS
# ============================================================
def _wait_for_ready(result_queue):
    ready = {}

    while len(ready) < 2:
        msg = result_queue.get()

        if msg.get("type") == "fatal":
            print("")
            print("FATAL WORKER ERROR:", msg.get("side"))
            print(msg.get("traceback", ""))
            raise RuntimeError(
                f"{msg.get('side')} initialization failed"
            )

        if msg.get("type") == "ready":
            ready[msg["side"]] = msg

    return ready


def _collect_cycle_results(
    result_queue,
    cycle_index,
):
    results = {}

    while len(results) < 2:
        msg = result_queue.get()

        if msg.get("type") == "fatal":
            print("")
            print("FATAL WORKER ERROR:", msg.get("side"))
            print(msg.get("traceback", ""))
            raise RuntimeError(
                f"{msg.get('side')} processing failed"
            )

        if (
            msg.get("type") == "cycle"
            and int(msg.get("cycle_index", -1))
            == int(cycle_index)
        ):
            results[msg["side"]] = msg

    return results


def _print_side_timing(side_label, result):
    """
    Print one side's timing breakdown.

    process_image_time already includes the module's normal read/detect/crop/
    resize/queue flow. The specific resize/save queue timings below are shown
    as sub-stage measurements and must NOT be added again to process_image_time.
    """
    process_time = float(
        result.get("process_image_time", 0.0)
    )
    resize_time = float(
        result.get("resize_time", 0.0)
    )
    original_save_queue = float(
        result.get("original_save_queue_time", 0.0)
    )
    resized_save_queue = float(
        result.get("resized_save_queue_time", 0.0)
    )
    flush_wait = float(
        result.get("png_flush_wait_time", 0.0)
    )
    full_time = float(
        result.get("elapsed", 0.0)
    )

    print(f"{side_label} timing")
    print(
        f"  process_image()       : "
        f"{process_time:.3f} sec"
    )
    print(
        f"  Resize operation      : "
        f"{resize_time:.3f} sec"
    )
    print(
        f"  Original save queue   : "
        f"{original_save_queue:.3f} sec"
    )
    print(
        f"  Resized save queue    : "
        f"{resized_save_queue:.3f} sec"
    )
    print(
        f"  PNG save/flush wait   : "
        f"{flush_wait:.3f} sec"
    )
    print(
        f"  FULL side cycle       : "
        f"{full_time:.3f} sec"
    )


# ============================================================
# 8. MAIN
# ============================================================
def main():
    base_dir = Path(__file__).resolve().parent

    sw1_code = _resolve_code_file(
        SIDEWALL1_CODE_FILE
    )
    sw2_code = _resolve_code_file(
        SIDEWALL2_CODE_FILE
    )

    sw1_images = _list_input_images(
        SIDEWALL1_INPUT_DIR,
        SIDEWALL1_TEMPLATE_IMAGE,
        SIDEWALL1_OUTPUT_DIR,
    )

    sw2_images = _list_input_images(
        SIDEWALL2_INPUT_DIR,
        SIDEWALL2_TEMPLATE_IMAGE,
        SIDEWALL2_OUTPUT_DIR,
    )

    print("=" * 92)
    print("SIDEWALL1 + SIDEWALL2 FUNCTION-BASED PARALLEL MAIN")
    print("=" * 92)

    print("SIDEWALL1 CODE  :", sw1_code)
    print("SIDEWALL1 INPUT :", SIDEWALL1_INPUT_DIR)
    print("SIDEWALL1 OUTPUT:", SIDEWALL1_OUTPUT_DIR)
    print("SIDEWALL1 RECIPE:", SIDEWALL1_RECIPE_JSON)
    print("SIDEWALL1 IMAGES:", len(sw1_images))

    print("")

    print("SIDEWALL2 CODE  :", sw2_code)
    print("SIDEWALL2 INPUT :", SIDEWALL2_INPUT_DIR)
    print("SIDEWALL2 OUTPUT:", SIDEWALL2_OUTPUT_DIR)
    print("SIDEWALL2 RECIPE:", SIDEWALL2_RECIPE_JSON)
    print("SIDEWALL2 IMAGES:", len(sw2_images))

    print("=" * 92)

    if not sw1_images or not sw2_images:
        raise RuntimeError(
            "Both Sidewall1 and Sidewall2 folders must contain images."
        )

    if (
        REQUIRE_EQUAL_IMAGE_COUNTS
        and len(sw1_images) != len(sw2_images)
    ):
        raise RuntimeError(
            "Sidewall1/Sidewall2 image counts are different. "
            f"SW1={len(sw1_images)}, SW2={len(sw2_images)}"
        )

    total_cycles = min(
        len(sw1_images),
        len(sw2_images),
    )

    # 3 participants:
    #     main controller
    #     Sidewall1 process
    #     Sidewall2 process
    cycle_barrier = Barrier(3)

    sw1_queue = Queue()
    sw2_queue = Queue()
    result_queue = Queue()

    p1 = Process(
        target=_side_worker,
        name="Sidewall1",
        args=(
            "Sidewall1",
            "sidewall1_runtime",
            str(sw1_code),
            SIDEWALL1_TEMPLATE_IMAGE,
            SIDEWALL1_INPUT_DIR,
            SIDEWALL1_OUTPUT_DIR,
            SIDEWALL1_RECIPE_JSON,
            sw1_queue,
            result_queue,
            cycle_barrier,
        ),
    )

    p2 = Process(
        target=_side_worker,
        name="Sidewall2",
        args=(
            "Sidewall2",
            "sidewall2_runtime",
            str(sw2_code),
            SIDEWALL2_TEMPLATE_IMAGE,
            SIDEWALL2_INPUT_DIR,
            SIDEWALL2_OUTPUT_DIR,
            SIDEWALL2_RECIPE_JSON,
            sw2_queue,
            result_queue,
            cycle_barrier,
        ),
    )

    # Start two independent OS processes.
    p1.start()
    p2.start()

    ready = _wait_for_ready(
        result_queue
    )

    print("")
    print("Both Sidewall modules initialized.")
    print(
        "Parallel execution     : YES - "
        "two independent worker processes"
    )
    print(
        "Cycle synchronization  : shared Barrier"
    )
    print("")

    combined_cycle_times = []
    sw1_cycle_times = []
    sw2_cycle_times = []

    success_cycles = 0
    failed_cycles = 0

    for zero_index in range(total_cycles):
        cycle_index = zero_index + 1

        sw1_path = sw1_images[zero_index]
        sw2_path = sw2_images[zero_index]

        print("-" * 92)
        print(
            f"CYCLE {cycle_index}/{total_cycles} | "
            f"SW1={sw1_path.name} | "
            f"SW2={sw2_path.name}"
        )

        # Give both workers their corresponding image first.
        sw1_queue.put({
            "cycle_index": cycle_index,
            "total_cycles": total_cycles,
            "image_path": str(sw1_path),
        })

        sw2_queue.put({
            "cycle_index": cycle_index,
            "total_cycles": total_cycles,
            "image_path": str(sw2_path),
        })

        # Main now joins SW1 and SW2 at the same barrier.
        # Barrier release -> BOTH process_image() paths start together.
        cycle_barrier.wait()

        results = _collect_cycle_results(
            result_queue,
            cycle_index,
        )

        sw1_result = results["Sidewall1"]
        sw2_result = results["Sidewall2"]

        sw1_t = float(sw1_result["elapsed"])
        sw2_t = float(sw2_result["elapsed"])

        pair_start = min(
            sw1_result["start"],
            sw2_result["start"],
        )

        pair_end = max(
            sw1_result["end"],
            sw2_result["end"],
        )

        combined_cycle = (
            pair_end - pair_start
        )

        start_skew_ms = abs(
            sw1_result["start"]
            - sw2_result["start"]
        ) * 1000.0

        parallel_start_ok = (
            start_skew_ms
            <= float(PARALLEL_START_VERIFY_MS)
        )

        cycle_ok = bool(
            sw1_result["ok"]
            and sw2_result["ok"]
        )

        sw1_cycle_times.append(sw1_t)
        sw2_cycle_times.append(sw2_t)
        combined_cycle_times.append(
            combined_cycle
        )

        if cycle_ok:
            success_cycles += 1
        else:
            failed_cycles += 1

        print("")
        _print_side_timing(
            "SIDEWALL1",
            sw1_result,
        )
        print("")
        _print_side_timing(
            "SIDEWALL2",
            sw2_result,
        )
        print("")
        print(
            f"Sidewall1 FULL time  : "
            f"{sw1_t:.3f} sec"
        )
        print(
            f"Sidewall2 FULL time  : "
            f"{sw2_t:.3f} sec"
        )
        print(
            f"Start synchronization: "
            f"{start_skew_ms:.1f} ms apart"
        )
        print(
            "PARALLEL START       : "
            + (
                "YES"
                if parallel_start_ok
                else "CHECK"
            )
        )
        print(
            f"COMBINED CYCLE TIME  : "
            f"{combined_cycle:.3f} sec"
        )
        print(
            "Cycle result         : "
            + (
                "PASS"
                if cycle_ok
                else "FAIL"
            )
        )

    # Stop persistent workers.
    sw1_queue.put(None)
    sw2_queue.put(None)

    p1.join()
    p2.join()

    print("")
    print("=" * 92)
    print("FINAL CYCLE SUMMARY")
    print("=" * 92)
    print(
        f"Tyre cycles          : "
        f"{total_cycles}"
    )
    print(
        f"Successful cycles    : "
        f"{success_cycles}"
    )
    print(
        f"Failed cycles        : "
        f"{failed_cycles}"
    )

    if combined_cycle_times:
        print(
            f"Average SW1 time     : "
            f"{sum(sw1_cycle_times) / len(sw1_cycle_times):.3f} sec"
        )
        print(
            f"Average SW2 time     : "
            f"{sum(sw2_cycle_times) / len(sw2_cycle_times):.3f} sec"
        )
        print(
            f"Average COMBINED cycle: "
            f"{sum(combined_cycle_times) / len(combined_cycle_times):.3f} sec/tyre"
        )
        print(
            f"Fastest combined cycle: "
            f"{min(combined_cycle_times):.3f} sec"
        )
        print(
            f"Slowest combined cycle: "
            f"{max(combined_cycle_times):.3f} sec"
        )

    print("=" * 92)

    if (
        p1.exitcode not in (0, None)
        or p2.exitcode not in (0, None)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    freeze_support()
    main()
