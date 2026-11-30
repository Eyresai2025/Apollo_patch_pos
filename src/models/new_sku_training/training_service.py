"""Version-aware New SKU training workers.

Version 1
    Existing patch-only PatchCore training.  The original V1 pipeline and
    artifact format remain unchanged.

Version 2
    DINOv2 full GOOD-memory-bank training driven by ``tile_size``.  The GUI
    writes a JSON run config and starts the config-driven V2 runner in a child
    process so the PyQt event loop stays responsive.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal  # type: ignore


class _TrainingWorkerBase(QThread):
    statusSignal = pyqtSignal(str)
    finishedSignal = pyqtSignal(dict)
    errorSignal = pyqtSignal(str)

    def __init__(self, config: Dict[str, Any], project_root: str, parent=None):
        super().__init__(parent)
        self.config = dict(config)
        self.project_root = Path(project_root).resolve()
        self._process: Optional[subprocess.Popen] = None

    def stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.terminate()
            except Exception:
                pass

    def _run_process(self, cmd: list[str], cwd: Path) -> list[str]:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        flags = (
            subprocess.CREATE_NO_WINDOW
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW")
            else 0
        )

        self._process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=flags,
        )

        recent: list[str] = []
        assert self._process.stdout is not None
        for raw in self._process.stdout:
            line = raw.rstrip("\r\n")
            if line:
                recent.append(line)
                recent = recent[-120:]
                self.statusSignal.emit(line)

        code = int(self._process.wait())
        self._process = None
        if code != 0:
            raise RuntimeError(
                f"Training process exited with code {code}.\n\n"
                + "\n".join(recent[-24:])
            )
        return recent

    def _run_v1_cycle(self, payload: Dict[str, Any], config_path: Path) -> Dict[str, Any]:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        script = (
            self.project_root
            / "src/models/new_sku_training/patch_only_pipeline/main_patch_training_cycle.py"
        )
        if not script.is_file():
            raise FileNotFoundError(f"Version-1 training script not found: {script}")

        cmd = [
            sys.executable,
            str(script),
            "--config",
            str(config_path),
            "--workers",
            str(max(1, int(payload.get("max_parallel_workers", 1)))),
        ]
        self._run_process(cmd, script.parent)

        summary_path = Path(payload["output_root"]) / "main_patch_training_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Version-1 training summary not found: {summary_path}")

        result = json.loads(summary_path.read_text(encoding="utf-8"))
        result["summary_path"] = str(summary_path)
        result["cycle_output_root"] = str(summary_path.parent)
        result["completed_at"] = datetime.now().isoformat(timespec="seconds")
        result["training_version"] = "v1"
        result["pipeline"] = "patchcore_v1"
        return result

    def _run_v2_cycle(self, payload: Dict[str, Any], config_path: Path) -> Dict[str, Any]:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        script = (
            self.project_root
            / "src/models/new_sku_training/dinov2_pipeline/dinov2_training_runner.py"
        )
        if not script.is_file():
            raise FileNotFoundError(f"Version-2 training script not found: {script}")

        cmd = [sys.executable, str(script), "--config", str(config_path)]
        process_error: Optional[Exception] = None
        try:
            self._run_process(cmd, script.parent)
        except Exception as exc:
            # The V2 runner always writes its JSON summary before returning a
            # failure code.  Reading it here lets Train All report per-side
            # partial success instead of discarding completed sides.
            process_error = exc

        summary_path = Path(payload["output_root"]) / "dinov2_training_summary.json"
        if not summary_path.is_file():
            if process_error is not None:
                raise process_error
            raise RuntimeError(f"Version-2 training summary not found: {summary_path}")

        result = json.loads(summary_path.read_text(encoding="utf-8"))
        result["summary_path"] = str(summary_path)
        result["cycle_output_root"] = str(summary_path.parent)
        result["completed_at"] = datetime.now().isoformat(timespec="seconds")
        result["training_version"] = "v2"
        result["pipeline"] = "dinov2_memory_bank"
        return result


    def _run_v3_cycle(self, payload: Dict[str, Any], config_path: Path) -> Dict[str, Any]:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        script = self.project_root / "src/models/new_sku_training/subpatch_runner.py"
        failure = None
        try:
            self._run_process([sys.executable, str(script), "--config", str(config_path)], script.parent)
        except Exception as exc:
            failure = exc
        summary_path = Path(payload["output_root"]) / "subpatch_training_summary.json"
        if not summary_path.exists():
            if failure:
                raise failure
            raise RuntimeError(f"SubPatch summary missing: {summary_path}")
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        result.update(summary_path=str(summary_path), cycle_output_root=str(summary_path.parent),
                      completed_at=datetime.now().isoformat(timespec="seconds"), training_version="v3", pipeline="subpatch_v3")
        return result


    def _run_v4_cycle(self, payload: Dict[str, Any], config_path: Path) -> Dict[str, Any]:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        script = self.project_root / "src/models/new_sku_training/resnet34_runner.py"
        if not script.is_file():
            raise FileNotFoundError(f"ResNet34 training runner missing: {script}")
        failure = None
        try:
            self._run_process([sys.executable, str(script), "--config", str(config_path)], script.parent)
        except Exception as exc:
            failure = exc
        summary_path = Path(payload["output_root"]) / "resnet34_training_summary.json"
        if not summary_path.is_file():
            if failure:
                raise failure
            raise RuntimeError(f"ResNet34 summary missing: {summary_path}")
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        result.update(summary_path=str(summary_path), cycle_output_root=str(summary_path.parent),
                      completed_at=datetime.now().isoformat(timespec="seconds"), training_version="v4", pipeline="resnet34_v4")
        return result


class LocalTrainingWorker(_TrainingWorkerBase):
    """Train the currently selected inspection side."""

    def run(self) -> None:
        try:
            version = str(self.config.get("training_version") or "v1").strip().lower()
            model = Path(str(self.config["out_path"])).resolve()
            role = str(self.config["role"])
            root = model.parent

            if version == "v4":
                payload = {"training_version": "v4", "pipeline": "resnet34_v4",
                           "sku_name": self.config.get("sku_name", ""), "output_root": str(root),
                           "jobs": [{"name": role, "enabled": True,
                                     "patch_folder": str(self.config["patch_folder"]), "out_model": str(model)}]}
                summary = self._run_v4_cycle(payload, root / "resnet34_training_run_config.json")
                item = (summary.get("results") or [])[0]
                if item.get("status") != "success":
                    raise RuntimeError(item.get("error", "ResNet34 training failed"))
                self.finishedSignal.emit({"sku_name": self.config.get("sku_name", ""), "role": role,
                    "display_name": self.config.get("display_name", role), "training_version": "v4",
                    "pipeline": "resnet34_v4", "model_path": item["out_model_path"],
                    "summary_path": summary["summary_path"], "patch_folder": item["patch_folder"],
                    "generated_training_patch_count": item.get("patch_image_count", 0),
                    "successful_input_count": item.get("successful_patch_image_count", 0),
                    "failed_input_count": 0, "memory_bank_shape": item.get("memory_bank_shape", []),
                    "total_pipeline_time": item.get("elapsed_seconds", 0)})
                return

            if version == "v3":
                payload = {"training_version":"v3", "pipeline":"subpatch_v3", "sku_name": self.config.get("sku_name", ""),
                           "output_root":str(root), "jobs":[{"name":role, "enabled":True,
                           "patch_folder":str(self.config["patch_folder"]), "out_model":str(model)}]}
                summary = self._run_v3_cycle(payload, root / "subpatch_training_run_config.json")
                item = (summary.get("results") or [])[0]
                if item.get("status") != "success":
                    raise RuntimeError(item.get("error", "SubPatch training failed"))
                self.finishedSignal.emit({"sku_name": self.config.get("sku_name", ""), "role":role,
                    "display_name":self.config.get("display_name", role), "training_version":"v3",
                    "pipeline":"subpatch_v3", "model_path":item["out_model_path"],
                    "summary_path":summary["summary_path"], "patch_folder":item["patch_folder"],
                    "generated_training_patch_count":item.get("patch_image_count",0),
                    "successful_input_count":item.get("successful_patch_image_count",0),
                    "failed_input_count":0,"memory_bank_shape":item.get("memory_bank_shape",[]),
                    "total_pipeline_time":item.get("elapsed_seconds",0)})
                return

            if version == "v2":
                v2_side = "inner" if role == "innerwall" else role
                payload = {
                    "training_version": "v2",
                    "pipeline": "dinov2_memory_bank",
                    "output_root": str(root),
                    "model_name": "facebook/dinov2-small",
                    "tile_size": int(self.config.get("tile_size", 672)),
                    "dino_patch_size": 14,
                    "embedding_dim": 384,
                    "device": "auto",
                    "save_as_fp16": False,
                    "recursive": True,
                    "progress_every": 20,
                    "overwrite": True,
                    "jobs": [
                        {
                            "name": v2_side,
                            "enabled": True,
                            "patch_folder": str(self.config["patch_folder"]),
                            "out_model": str(model),
                            "tile_size": int(self.config.get("tile_size", 672)),
                        }
                    ],
                }
                summary = self._run_v2_cycle(
                    payload, root / "dinov2_training_run_config.json"
                )
                item = (summary.get("results") or [])[0]
                if item.get("status") != "success":
                    raise RuntimeError(str(item.get("error", "Version-2 training failed")))

                result = {
                    "sku_name": self.config.get("sku_name"),
                    "role": role,
                    "display_name": self.config.get("display_name", role),
                    "training_version": "v2",
                    "pipeline": "dinov2_memory_bank",
                    "model_path": item.get("out_model_path", str(model)),
                    "summary_path": summary.get("summary_path", ""),
                    "patch_folder": self.config["patch_folder"],
                    "generated_training_patch_count": int(
                        item.get("patch_image_count", 0) or 0
                    ),
                    "successful_input_count": int(
                        item.get("successful_patch_image_count", 0) or 0
                    ),
                    "failed_input_count": int(
                        item.get("failed_patch_image_count", 0) or 0
                    ),
                    "memory_bank_shape": [
                        int(item.get("memory_bank_patch_count", 0) or 0),
                        int(item.get("memory_bank_feature_dimension", 384) or 384),
                    ],
                    "tile_size": int(item.get("tile_size", self.config.get("tile_size", 672))),
                    "dino_patch_size": int(item.get("dino_patch_size", 14) or 14),
                    "grid_size": int(item.get("grid_size", 0) or 0),
                    "features_per_image": int(item.get("features_per_image", 0) or 0),
                    "model_name": str(item.get("model_name", "facebook/dinov2-small")),
                    "embedding_dim": int(
                        item.get("memory_bank_feature_dimension", 384) or 384
                    ),
                    "total_pipeline_time": float(item.get("elapsed_seconds", 0.0) or 0.0),
                }
                self.finishedSignal.emit(result)
                return

            # ----------------------------- Version 1 -----------------------------
            payload = {
                "cycle_name": f"{role}_patch_only_training",
                "output_root": str(root),
                "max_parallel_workers": 1,
                "cuda_visible_devices": "0",
                "cpu_threads_per_worker": 1,
                "device": "auto",
                "image_batch_size": int(self.config.get("batch_size", 32)),
                "num_workers": int(self.config.get("num_workers", 0)),
                "input_size": 224,
                "feature_patch_size": 3,
                "coreset_percentage": float(self.config.get("coreset_percentage", 0.1)),
                "seed": 0,
                "recursive": bool(self.config.get("recursive", True)),
                "jobs": [
                    {
                        "name": role,
                        "enabled": True,
                        "patch_folder": str(self.config["patch_folder"]),
                        "out_model": str(model),
                    }
                ],
            }
            summary = self._run_v1_cycle(payload, root / "patch_training_run_config.json")
            item = (summary.get("results") or [])[0]
            if item.get("status") != "success":
                raise RuntimeError(str(item.get("error", "Version-1 training failed")))

            result = {
                "sku_name": self.config.get("sku_name"),
                "role": role,
                "display_name": self.config.get("display_name", role),
                "training_version": "v1",
                "pipeline": "patchcore_v1",
                "model_path": item.get("out_model_path", str(model)),
                "summary_path": summary.get("summary_path", ""),
                "worker_log": item.get("worker_log", ""),
                "patch_folder": self.config["patch_folder"],
                "generated_training_patch_count": int(item.get("patch_image_count", 0) or 0),
                "successful_input_count": int(
                    item.get("successful_patch_image_count", 0) or 0
                ),
                "failed_input_count": int(item.get("failed_patch_image_count", 0) or 0),
                "memory_bank_shape": [
                    int(item.get("memory_bank_patch_count", 0) or 0),
                    int(item.get("memory_bank_feature_dimension", 0) or 0),
                ],
                "coreset_percentage": float(
                    self.config.get("coreset_percentage", 0.10)
                ),
                "batch_size": int(self.config.get("batch_size", 32)),
                "num_workers": int(self.config.get("num_workers", 0)),
                "total_pipeline_time": float(item.get("elapsed_seconds", 0) or 0),
            }
            self.finishedSignal.emit(result)

        except Exception as exc:
            self._process = None
            self.errorSignal.emit(f"{type(exc).__name__}: {exc}")


class FiveSideTrainingWorker(_TrainingWorkerBase):
    """Train all five sides for the selected training version."""

    def run(self) -> None:
        try:
            payload = dict(self.config)
            version = str(payload.get("training_version") or "v1").strip().lower()
            root = Path(str(payload["cycle_config_root"])).resolve()
            payload.pop("cycle_config_root", None)

            if version == "v4":
                result = self._run_v4_cycle(payload, root / "resnet34_five_side_training_config.json")
            elif version == "v3":
                result = self._run_v3_cycle(payload, root / "subpatch_five_side_training_config.json")
            elif version == "v2":
                result = self._run_v2_cycle(
                    payload, root / "dinov2_five_side_training_config.json"
                )
            else:
                result = self._run_v1_cycle(
                    payload, root / "main_patch_training_config.json"
                )

            self.finishedSignal.emit(result)
        except Exception as exc:
            self._process = None
            self.errorSignal.emit(f"{type(exc).__name__}: {exc}")
