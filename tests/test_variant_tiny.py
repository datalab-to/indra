"""Tests for the <1 MB Latin-only ``variant="tiny"`` model set selection."""

from __future__ import annotations

import types

import pytest

import indra_ocr
from indra_ocr import cli, models, parallel


def _make_core_dir(path, files=models.TINY_FILES):
    path.mkdir(parents=True, exist_ok=True)
    for f in files:
        (path / f).write_text("")
    return path


def test_variants_use_their_own_repo_and_tag():
    assert set(models.VARIANTS) == {"default", "tiny"} == set(models.REPOS)
    assert models.VARIANTS["default"] == models.HF_REVISION
    assert models.VARIANTS["tiny"] == models.HF_TINY_REVISION
    assert models.REPOS["default"] == models.HF_REPO == "datalab-to/indra-ocr"
    assert models.REPOS["tiny"] == models.HF_TINY_REPO == "datalab-to/indra-tiny"


def test_resolve_variant_defaults_and_errors():
    assert models.resolve_variant("default", math=None) == ("default", True)
    assert models.resolve_variant("default", math=False) == ("default", False)
    assert models.resolve_variant("tiny", math=None) == ("tiny", False)
    assert models.resolve_variant("tiny", math=False) == ("tiny", False)

    with pytest.raises(ValueError, match="unknown model variant"):
        models.resolve_variant("huge")

    with pytest.raises(models.ModelError, match="math"):
        models.resolve_variant("tiny", math=True)


def test_model_dir_downloads_tiny_tag_from_tiny_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("INDRA_OCR_MODEL_DIR", raising=False)
    tiny_dir = _make_core_dir(tmp_path / "tiny")
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tiny_dir)

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    got = models.model_dir(variant="tiny")
    assert got == tiny_dir
    assert len(calls) == 1
    repo_id, kw = calls[0]
    assert repo_id == models.HF_TINY_REPO
    assert kw["revision"] == models.HF_TINY_REVISION
    assert kw["local_files_only"] is True
    for mf in models.MATH_FILES:
        assert mf in kw["ignore_patterns"]


def test_model_dir_explicit_revision_overrides_variant(tmp_path, monkeypatch):
    monkeypatch.delenv("INDRA_OCR_MODEL_DIR", raising=False)
    tiny_dir = _make_core_dir(tmp_path / "custom")
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tiny_dir)

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    got = models.model_dir(variant="tiny", revision="tiny-custom")
    assert got == tiny_dir
    # The override changes the tag, not the repo.
    assert calls[0][0] == models.HF_TINY_REPO
    assert calls[0][1]["revision"] == "tiny-custom"


def test_model_dir_tiny_downloads_public_tag(tmp_path, monkeypatch):
    monkeypatch.delenv("INDRA_OCR_MODEL_DIR", raising=False)
    tiny_dir = _make_core_dir(tmp_path / "pub_tiny")
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tiny_dir)

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    got = models.model_dir(variant="tiny")
    assert got == tiny_dir
    assert calls[0][0] == "datalab-to/indra-tiny"
    assert calls[0][1]["revision"] == "v1"


def test_model_dir_tiny_redownloads_partial_cache(tmp_path, monkeypatch):
    """A cached tiny snapshot missing a model (e.g. an interrupted download) is not
    used: model_dir downloads again instead of running without tables."""
    monkeypatch.delenv("INDRA_OCR_MODEL_DIR", raising=False)
    partial = _make_core_dir(tmp_path / "partial", files=models.FILES)
    full = _make_core_dir(tmp_path / "full")
    calls = []

    def fake_snapshot_download(repo_id, local_files_only=False, **kwargs):
        calls.append(local_files_only)
        return str(partial if local_files_only else full)

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    assert models.model_dir(variant="tiny") == full
    assert calls == [True, False]


def test_model_dir_tiny_local_folder_stays_permissive(tmp_path):
    """An explicit local folder needs only the core files, as before."""
    core = _make_core_dir(tmp_path / "core", files=models.FILES)
    assert models.model_dir(core, variant="tiny") == core


def test_model_dir_tiny_rejects_a_default_folder(tmp_path):
    """--variant tiny with a default model folder fails instead of running the default models."""
    folder = _make_core_dir(tmp_path / "default", files=models.TINY_FILES + ("rec_cjk.onnx",))
    with pytest.raises(models.ModelError, match="holds the default models"):
        models.model_dir(folder, variant="tiny")


def test_model_dir_default_rejects_a_tiny_folder(tmp_path):
    """A tiny folder needs --variant tiny (which also checks onnxruntime), with or without math."""
    folder = _make_core_dir(tmp_path / "tiny")
    for math in (False, True):
        with pytest.raises(models.ModelError, match="pass --variant tiny"):
            models.model_dir(folder, math=math)


def test_cli_tiny_math_is_a_usage_error(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        cli.main(["x.png", "--variant", "tiny", "--math", "--out", str(out)])
    assert e.value.code == 2
    assert not out.exists()


def test_model_dir_tiny_rejects_old_onnxruntime(tmp_path, monkeypatch):
    tiny_dir = _make_core_dir(tmp_path / "tiny")
    monkeypatch.setitem(
        __import__("sys").modules,
        "onnxruntime",
        types.SimpleNamespace(__version__="1.18.1"),
    )
    with pytest.raises(models.ModelError, match="onnxruntime >= 1.19"):
        models.model_dir(tiny_dir, variant="tiny")

    # The default variant does not enforce the opset-21 INT4 version check.
    core = _make_core_dir(tmp_path / "core", files=models.FILES)
    assert models.model_dir(core, variant="default") == core


def test_load_tiny_defaults_math_false(tmp_path, monkeypatch):
    tiny_dir = _make_core_dir(tmp_path / "tiny")
    seen = {}

    def fake_model_dir(path=None, revision=None, math=False, variant="default"):
        seen["model_dir"] = (path, math, variant)
        return tiny_dir

    def fake_ort_ocr(folder, **kwargs):
        seen["ort_ocr"] = (folder, kwargs)
        return object()

    monkeypatch.setattr(indra_ocr, "model_dir", fake_model_dir)
    monkeypatch.setattr(indra_ocr, "OrtOCR", fake_ort_ocr)

    conv = indra_ocr.load(path=tiny_dir, variant="tiny")
    assert isinstance(conv, indra_ocr.Converter)
    assert seen["model_dir"] == (tiny_dir, False, "tiny")
    assert seen["ort_ocr"][1]["math"] is False

    # Default variant keeps math=True by default.
    indra_ocr.load(path=tiny_dir)
    assert seen["model_dir"] == (tiny_dir, True, "default")
    assert seen["ort_ocr"][1]["math"] is True


def test_convert_many_resolves_tiny_before_workers(tmp_path, monkeypatch):
    tiny_dir = _make_core_dir(tmp_path / "tiny")
    seen = {}

    def fake_model_dir(path=None, revision=None, math=False, variant="default"):
        seen["model_dir"] = (path, math, variant)
        return tiny_dir

    def fake_serial(paths, plan, max_pages, password, threads, load_kwargs):
        seen["serial"] = dict(load_kwargs)
        return iter(())

    monkeypatch.setattr(models, "model_dir", fake_model_dir)
    monkeypatch.setattr(parallel, "_serial", fake_serial)

    list(parallel.convert_many([], path=tiny_dir, variant="tiny"))
    assert seen["model_dir"] == (tiny_dir, False, "tiny")
    assert seen["serial"]["variant"] == "tiny"
    assert seen["serial"]["math"] is False


def test_cli_variant_tiny_flags(tmp_path, monkeypatch, capsys):
    img = tmp_path / "dummy.png"
    img.write_bytes(b"")
    seen = {}

    def fake_convert_many(paths, **kwargs):
        seen.update(kwargs)
        return iter(())

    monkeypatch.setattr(cli, "convert_many", fake_convert_many)

    rc = cli.main([str(img), "--variant", "tiny"])
    assert rc == 0
    assert seen["variant"] == "tiny"
    assert seen["math"] is None  # resolved to False by convert_many/resolve_variant

    # --variant tiny --math is a usage error (test_cli_tiny_math_is_a_usage_error).
    with pytest.raises(SystemExit) as e:
        cli.main([str(img), "--variant", "tiny", "--math"])
    assert e.value.code == 2
    assert "has no math models" in capsys.readouterr().err
