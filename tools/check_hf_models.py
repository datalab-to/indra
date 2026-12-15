"""Check that the Hugging Face tags this package pins exist and hold the right files.

The release workflow runs this before uploading to PyPI, so a release can't ship
pointing at weights that aren't on the Hub yet (or at a tag that lost files):

    python tools/check_hf_models.py

For each variant in ``indra_ocr.models.VARIANTS`` it checks that
- the revision is a tag (not a branch, which can move) of the variant's public repo
  (``indra_ocr.models.REPOS``);
- the tag holds the files that variant needs;
- what the package downloads from it stays under the variant's size limit (a
  variant branch that inherited ``main``'s files would download the default
  models instead).

It needs no token: it reads the public repo. Exit status 1 if any check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":  # run from a checkout; tests import the installed package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from indra_ocr.models import (
    FILES,
    MATH_FILES,
    REPOS,
    TINY_FILES,
    VARIANTS,
    download_patterns,
)

# The files each variant must have, and whether the package downloads its math models.
# The pipeline treats most model files as optional (a missing rec_cjk.onnx falls back to the
# Latin recognizer), so list every file a variant ships: a tag that loses one fails here
# instead of silently reading less.
DEFAULT_FILES = (
    FILES
    + MATH_FILES
    + (
        "hw.onnx",  # handwriting
        "rec_hw.onnx",
        "rec_cjk.onnx",  # script groups
        "rec_rtl.onnx",
        "rec_world.onnx",
        "script.onnx",
        "lm.npz",  # language models
        "lm_cjk.npz",
        "lm_world.npz",
        "orient.onnx",  # orientation
        "rotcls.onnx",
        "tsr_rel.onnx",  # tables
        "tsr_split.onnx",
        "tsr_refine.onnx",
        "table_verify.json",
        "math_accept.json",  # math extras
        "math_gate.json",
        "math_span.onnx",
        "math_span.json",
        "math_span_img.onnx",
        "math_span_img.json",
    )
)
REQUIRED = {"default": (DEFAULT_FILES, True), "tiny": (TINY_FILES, False)}
# The most the package may download for each variant, in bytes.
MAX_BYTES = {"default": 200_000_000, "tiny": 2_000_000}


def check(
    api, variants: dict[str, tuple[str, str]] | None = None
) -> tuple[list[str], list[str]]:
    """(report lines, errors) for ``variants`` (name -> (repo, revision)).

    By default, every variant the package pins: ``REPOS`` and ``VARIANTS``."""
    from huggingface_hub.utils import filter_repo_objects

    if variants is None:
        variants = {name: (REPOS[name], rev) for name, rev in VARIANTS.items()}
    report: list[str] = []
    errors: list[str] = []
    for name, (repo, rev) in variants.items():
        if name not in REQUIRED:
            errors.append(f"{name}: no required files listed in {Path(__file__).name}")
            continue
        tags = {t.name: t.target_commit for t in api.list_repo_refs(repo).tags}
        if rev not in tags:
            errors.append(f"{name}: {repo} has no tag {rev!r}")
            continue
        files = {
            f.path: f.size
            for f in api.list_repo_tree(repo, revision=rev, recursive=True)
            if getattr(f, "size", None) is not None
        }
        required, math = REQUIRED[name]
        allow, ignore = download_patterns(math=math)
        fetched = list(
            filter_repo_objects(files, allow_patterns=allow, ignore_patterns=ignore)
        )
        # What the package downloads must be exactly the variant's files: the pipeline
        # runs any optional model it finds, so an extra file changes the output.
        missing = [f for f in required if f not in fetched]
        if missing:
            errors.append(f"{name}: tag {rev!r} lacks {', '.join(missing)}")
        extra = sorted(set(fetched) - set(required))
        if extra:
            errors.append(
                f"{name}: tag {rev!r} has files outside {name}: {', '.join(extra)}"
            )
        size = sum(files[f] for f in fetched)
        if size > MAX_BYTES[name]:
            errors.append(
                f"{name}: the package would download {size:,} bytes from tag {rev!r} "
                f"(limit {MAX_BYTES[name]:,}); does the tag hold another variant's files?"
            )
        report.append(
            f"{name}: {repo}@{rev} -> {tags[rev][:12]}, {len(fetched)} files, {size:,} bytes"
        )
    return report, errors


def main() -> int:
    from huggingface_hub import HfApi

    report, errors = check(HfApi(token=False))
    for line in report:
        print(line)
    for e in errors:
        print(f"::error::{e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
