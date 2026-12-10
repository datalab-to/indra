"""tools/check_hf_models.py with a fake Hub API (no network)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

_spec = importlib.util.spec_from_file_location(
    "check_hf_models",
    Path(__file__).resolve().parents[1] / "tools" / "check_hf_models.py",
)
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)

TINY = {f: 100_000 for f in chk.REQUIRED["tiny"][0]}
DEFAULT = {f: 5_000_000 for f in chk.REQUIRED["default"][0]}


class FakeApi:
    def __init__(self, tags):
        self.tags = tags  # tag -> {path: size}

    def list_repo_refs(self, repo):
        return NS(tags=[NS(name=t, target_commit="c" * 40) for t in self.tags])

    def list_repo_tree(self, repo, revision, recursive):
        return [NS(path=p, size=s) for p, s in self.tags[revision].items()]


def test_passes_when_tags_hold_their_files():
    api = FakeApi({"v1": DEFAULT, "tiny-v1": TINY})
    report, errors = chk.check(api, variants={"default": "v1", "tiny": "tiny-v1"})
    assert errors == []
    assert len(report) == 2


def test_missing_tag():
    _, errors = chk.check(FakeApi({"v1": DEFAULT}), variants={"tiny": "tiny-v1"})
    assert errors == ["tiny: datalab-to/indra-ocr has no tag 'tiny-v1'"]


def test_missing_file():
    files = dict(TINY)
    del files["tsr_rel.onnx"]
    _, errors = chk.check(FakeApi({"tiny-v1": files}), variants={"tiny": "tiny-v1"})
    assert errors == ["tiny: tag 'tiny-v1' lacks tsr_rel.onnx"]


def test_tiny_tag_with_inherited_default_files_is_too_big():
    files = {**DEFAULT, **TINY, "rec_cjk.onnx": 20_000_000}
    _, errors = chk.check(FakeApi({"tiny-v1": files}), variants={"tiny": "tiny-v1"})
    assert any("would download" in e for e in errors)
    assert any("has files outside tiny" in e for e in errors)


def test_every_pinned_variant_has_requirements():
    assert set(chk.VARIANTS) <= set(chk.REQUIRED)


def test_extra_file_on_tag():
    files = {**TINY, "tsr_refine.onnx": 50_000}
    _, errors = chk.check(FakeApi({"tiny-v1": files}), variants={"tiny": "tiny-v1"})
    assert errors == ["tiny: tag 'tiny-v1' has files outside tiny: tsr_refine.onnx"]


def test_required_file_the_package_does_not_download():
    """A required file on the tag that the download patterns skip still counts as missing."""
    files = {**TINY, "notes/table_verify.json": 1}
    del files["table_verify.json"]
    _, errors = chk.check(FakeApi({"tiny-v1": files}), variants={"tiny": "tiny-v1"})
    assert errors == ["tiny: tag 'tiny-v1' lacks table_verify.json"]
