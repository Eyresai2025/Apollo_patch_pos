
import json
import sys
from types import ModuleType

import pytest

from src.COMMON import lab_camera_cycle as lab


@pytest.fixture
def lab_env(tmp_path, monkeypatch):
    env = {
        "APOLLO_RUNTIME_ROOT": str(tmp_path),
        "LAB_CAMERA_MODE_ENABLED": "True",
        "LAB_SKU_NAME": "SKU_001",
        "LAB_ACTIVE_SIDES": "sidewall1,tread",
        "PATCHCORE_R_SOURCE_SIDE": "sidewall1",
        "LAB_PATCHCORE_DEVICE": "cpu",
    }

    monkeypatch.setattr(
        lab, "load_env_file", lambda *a, **k: dict(env)
    )

    return tmp_path


def test_default_camera_sides_preserved(lab_env):
    cfg = lab.read_lab_camera_config()

    assert cfg.active_sides == ["sidewall1", "tread"]


def test_independent_inspection_selection(lab_env):
    cfg = lab.read_lab_camera_config(
        selected_sides=["sidewall1", "innerwall"]
    )

    assert cfg.active_sides == ["sidewall1", "innerwall"]

    original = lab.read_lab_camera_config()

    assert original.active_sides == ["sidewall1", "tread"]


def test_empty_selection_rejected(lab_env):
    with pytest.raises(ValueError):
        lab.read_lab_camera_config(selected_sides=[])


def test_invalid_side_rejected(lab_env):
    with pytest.raises(ValueError):
        lab.read_lab_camera_config(
            selected_sides=["invalid_side"]
        )


@pytest.mark.parametrize("side", [
    "innerwall", "tread", "bead"
])
def test_missing_anchor_rejected(lab_env, side):
    with pytest.raises(ValueError, match="R-anchor"):
        lab.read_lab_camera_config(
            selected_sides=[side]
        )


def test_detect_available_images(lab_env):
    folder = lab_env / "capture"
    folder.mkdir()

    (folder / "sidewall1.png").touch()
    (folder / "innerwall.png").touch()

    available, errors = lab.scan_existing_lab_sides(folder)

    assert set(available) == {"sidewall1", "innerwall"}

    assert set(errors) == {
        "sidewall2", "tread", "bead"
    }


def test_ambiguous_images_rejected(lab_env):
    folder = lab_env / "capture"
    folder.mkdir()

    (folder / "sidewall1.png").touch()
    (folder / "sidewall1.tiff").touch()

    available, errors = lab.scan_existing_lab_sides(folder)

    assert "sidewall1" not in available
    assert "Ambiguous" in errors["sidewall1"]


def test_disabled_live_camera_rejected(lab_env):
    with pytest.raises(ValueError, match="not enabled"):
        lab.run_lab_camera_cycle(
            selected_sides=["sidewall2"]
        )


@pytest.mark.parametrize(
    "method,expected",
    [
        ("patchcore", {"patchcore"}),
        ("dinov2", {"dinov2"}),
        ("subpatch", {"subpatch"}),
        ("resnet34", {"resnet34"}),
        ("compare", {"patchcore", "dinov2"}),
        ("compare_all", {
            "patchcore", "dinov2", "subpatch"
        }),
        ("compare_four", {
            "patchcore", "dinov2",
            "subpatch", "resnet34"
        }),
    ],
)
@pytest.mark.parametrize(
    "selected",
    [
        ["sidewall1"],
        ["sidewall1", "innerwall"],
        list(lab.ALL_SIDES),
    ],
)
def test_selected_sides_reach_algorithms(
    lab_env, monkeypatch, method, expected, selected
):
    folder = lab_env / "capture"
    folder.mkdir()

    for side in lab.ALL_SIDES:
        (folder / f"{side}.png").touch()

    calls = {}

    def preload(**kwargs):
        assert kwargs["sides_to_run"] == selected
        return {}

    def patchcore(**kwargs):
        assert kwargs["sides_to_run"] == selected
        calls["patchcore"] = set(kwargs["image_map"])
        return {"final_label": "GOOD"}

    engine = ModuleType("src.COMMON.cycle_engine")
    engine.preload_live_runtimes = preload
    engine.run_cycle = patchcore

    monkeypatch.setitem(
        sys.modules, engine.__name__, engine
    )

    def install_adapter(module_name, fn_name, algorithm):
        module = ModuleType(module_name)

        def runner(
            media_root, sku, image_map, output_dir, callback
        ):
            calls[algorithm] = set(image_map)
            return {"status": "completed"}

        setattr(module, fn_name, runner)

        monkeypatch.setitem(
            sys.modules, module_name, module
        )

    install_adapter(
        "src.COMMON.lab_dinov2_adapter",
        "run_dinov2_v10",
        "dinov2",
    )

    install_adapter(
        "src.COMMON.lab_subpatch_adapter",
        "run_subpatch_v3",
        "subpatch",
    )

    install_adapter(
        "src.COMMON.lab_resnet34_adapter",
        "run_resnet34_v4",
        "resnet34",
    )

    result = lab.run_lab_camera_cycle(
        existing_capture_dir=folder,
        inference_method=method,
        selected_sides=selected,
    )

    assert set(result["algorithms"]) == expected
    assert set(result["image_map"]) == set(selected)
    assert set(calls) == expected

    for algorithm in expected:
        assert calls[algorithm] == set(selected)

    assert result["plc_enabled"] is False
    assert result["send_result_to_plc"] is False

    assert not (
        folder / "lab_capture_metadata.json"
    ).exists()

    second_result = lab.run_lab_camera_cycle(
        existing_capture_dir=folder,
        inference_method=method,
        selected_sides=selected,
    )

    assert (
        result["output_dir"]
        != second_result["output_dir"]
    )
