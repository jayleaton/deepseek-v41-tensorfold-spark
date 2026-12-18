"""Unit tests for scripts/vision/vision_encoder.py LRU cache env/CLI defaults."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import engine_settings  # noqa: E402
from redact import secret_name  # noqa: E402


def _load_vision_encoder(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    fake_pil = types.ModuleType("PIL")
    fake_image = types.ModuleType("PIL.Image")
    fake_image.MAX_IMAGE_PIXELS = 0
    fake_pil.Image = fake_image
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image)
    spec = importlib.util.spec_from_file_location("vision_encoder_test_mod", ROOT / "scripts/vision/vision_encoder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vision_cache_defaults_env_and_cli_override(monkeypatch):
    mod = _load_vision_encoder(monkeypatch)
    monkeypatch.delenv("TF_VISION_CACHE_ENTRIES", raising=False)
    monkeypatch.delenv("TF_VISION_CACHE_MIB", raising=False)

    opts = mod.parse_args([])
    assert (opts.cache_entries, opts.cache_mib) == (128, 1024)

    monkeypatch.setenv("TF_VISION_CACHE_ENTRIES", "512")
    monkeypatch.setenv("TF_VISION_CACHE_MIB", " 4096 ")
    opts = mod.parse_args([])
    assert (opts.cache_entries, opts.cache_mib) == (512, 4096)

    opts = mod.parse_args(["--cache-entries", "0", "--cache-mib", "256"])
    assert (opts.cache_entries, opts.cache_mib) == (0, 256)

    monkeypatch.setenv("TF_VISION_CACHE_ENTRIES", "0")
    monkeypatch.setenv("TF_VISION_CACHE_MIB", "   ")
    opts = mod.parse_args([])
    assert (opts.cache_entries, opts.cache_mib) == (0, 1024)


@pytest.mark.parametrize("var", ["TF_VISION_CACHE_ENTRIES", "TF_VISION_CACHE_MIB"])
@pytest.mark.parametrize("bad", ["abc", "-1"])
def test_vision_cache_env_rejects_invalid_values(monkeypatch, var, bad, capsys):
    mod = _load_vision_encoder(monkeypatch)
    monkeypatch.delenv("TF_VISION_CACHE_ENTRIES", raising=False)
    monkeypatch.delenv("TF_VISION_CACHE_MIB", raising=False)
    monkeypatch.setenv(var, bad)
    with pytest.raises(SystemExit) as exc:
        mod.parse_args([])
    assert exc.value.code == 2
    assert var in capsys.readouterr().err


def test_vision_cache_env_names_are_non_secret_recipe_settings():
    _, settings = engine_settings.manifest()
    names = ["TF_VISION_CACHE_ENTRIES", "TF_VISION_CACHE_MIB"]
    assert all(not secret_name(n) for n in names)
    assert set(names) <= engine_settings.RECIPE_NAMES
    assert not engine_settings.forwarded(names, settings)
    assert not engine_settings.ignored(names, settings)
