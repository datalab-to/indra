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


MAIN, SMALL = "datalab-to/indra-ocr", "datalab-to/indra-tiny"
TINY_V1 = {"tiny": (SMALL, "v1")}


class FakeApi:
    def __init__(self, repos):
        self.repos = repos  # repo -> {tag: {path: size}}

    def list_repo_refs(self, repo):
        tags = self.repos.get(repo, {})
        return NS(tags=[NS(name=t, target_commit="c" * 40) for t in tags])

    def list_repo_tree(self, repo, revision, recursive):
        return [NS(path=p, size=s) for p, s in self.repos[repo][revision].items()]


def tiny_api(files):
    return FakeApi({SMALL: {"v1": files}})


def test_passes_when_tags_hold_their_files():
    api = FakeApi({MAIN: {"v1.2.0": DEFAULT}, SMALL: {"v1": TINY}})
    variants = {"default": (MAIN, "v1.2.0"), "tiny": (SMALL, "v1")}
    report, errors = chk.check(api, variants=variants)
    assert errors == []
    assert report[1].startswith("tiny: datalab-to/indra-tiny@v1 -> ")


def test_default_checks_each_variant_in_its_own_repo():
    pinned = chk.VARIANTS
    api = FakeApi({MAIN: {pinned["default"]: DEFAULT}, SMALL: {pinned["tiny"]: TINY}})
    report, errors = chk.check(api)
    assert errors == []
    assert [r.split("@")[0] for r in report] == [
        "default: datalab-to/indra-ocr",
        "tiny: datalab-to/indra-tiny",
    ]


def test_tag_in_the_wrong_repo_is_missing():
    """The tiny tag on the default repo (where 1.3.0 found it) doesn't count."""
    api = FakeApi({MAIN: {"v1": TINY}})
    _, errors = chk.check(api, variants=TINY_V1)
    assert errors == ["tiny: datalab-to/indra-tiny has no tag 'v1'"]


def test_missing_file():
    files = dict(TINY)
    del files["tsr_rel.onnx"]
    _, errors = chk.check(tiny_api(files), variants=TINY_V1)
    assert errors == ["tiny: tag 'v1' lacks tsr_rel.onnx"]


def test_tiny_tag_with_inherited_default_files_is_too_big():
    files = {**DEFAULT, **TINY, "rec_cjk.onnx": 20_000_000}
    _, errors = chk.check(tiny_api(files), variants=TINY_V1)
    assert any("would download" in e for e in errors)
    assert any("has files outside tiny" in e for e in errors)


def test_every_pinned_variant_has_requirements_and_a_repo():
    assert set(chk.VARIANTS) <= set(chk.REQUIRED)
    assert set(chk.VARIANTS) == set(chk.REPOS)


def test_extra_file_on_tag():
    files = {**TINY, "tsr_refine.onnx": 50_000}
    _, errors = chk.check(tiny_api(files), variants=TINY_V1)
    assert errors == ["tiny: tag 'v1' has files outside tiny: tsr_refine.onnx"]


def test_required_file_the_package_does_not_download():
    """A required file on the tag that the download patterns skip still counts as missing."""
    files = {**TINY, "notes/table_verify.json": 1}
    del files["table_verify.json"]
    _, errors = chk.check(tiny_api(files), variants=TINY_V1)
    assert errors == ["tiny: tag 'v1' lacks table_verify.json"]
