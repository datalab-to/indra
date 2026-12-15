"""Model files: a local folder, or a download from the Hugging Face repo."""

from __future__ import annotations

import os
from pathlib import Path

# The Hugging Face repos and the tags the package downloads: one per model variant.
# Never move a published tag: a machine that already downloaded it keeps the old files.
# New weights get a new tag (v2) and a new package version.
# The default models (modified OpenRAIL-M) and the tiny ones (Apache 2.0) are in separate
# repos, so each repo carries one license.  indra-ocr 1.3.0 downloaded the same tiny files
# from the tiny-v1 tag of HF_REPO; that tag stays in place for it.
HF_REPO = "datalab-to/indra-ocr"
HF_REVISION = "v1.2.0"
HF_TINY_REPO = "datalab-to/indra-tiny"
HF_TINY_REVISION = "v1"
VARIANTS = {"default": HF_REVISION, "tiny": HF_TINY_REVISION}
REPOS = {"default": HF_REPO, "tiny": HF_TINY_REPO}
# Tiny uses opset-21 INT4 models (orient, tsr_split, tsr_rel), which need onnxruntime >= 1.19.
MIN_TINY_ORT_VERSION = (1, 19)
FILES = ("det.onnx", "rec.onnx", "order.onnx", "meta.json")
# Every file of the tiny variant: a download of it must leave all of them.
TINY_FILES = FILES + ("orient.onnx", "tsr_split.onnx", "tsr_rel.onnx", "table_verify.json")
# Models only the default variant has: a local folder with any of them is a default folder.
DEFAULT_ONLY_FILES = (
    "rec_cjk.onnx",
    "rec_rtl.onnx",
    "rec_world.onnx",
    "rec_hw.onnx",
    "hw.onnx",
    "script.onnx",
    "rotcls.onnx",
    "tsr_refine.onnx",
    "lm.npz",
)


class ModelError(OSError):
    """The models are not available: a download failed (no network, no access)
    or a local model folder lacks files."""


MATH_FILES = (
    "mathcls.onnx",
    "math_enc.onnx",
    "math_dec_init.onnx",
    "math_dec_step_kv.onnx",
    "math_meta.json",
)
# The older MathRec decoder step (stacked caches, same tokens as
# math_dec_step_kv.onnx).  Downloads skip it.  A local model folder from before
# math_dec_step_kv.onnx works with it in place of that file.
MATH_STEP_STACKED = "math_dec_step.onnx"


# Optional math files: downloaded with the math models, never required (an older
# model folder without them keeps the default behavior).
# the accept head and the read gate (math.MathReader) and the image span tagger (math_span_img.py)
MATH_OPTIONAL = (
    "math_accept.json",
    "math_gate.json",
    "math_span_img.onnx",
    "math_span_img.json",
)


def download_patterns(math: bool = False) -> tuple[list[str], list[str]]:
    """(allow_patterns, ignore_patterns) for the Hub download of the models."""
    allow = [
        "*.onnx",
        "meta.json",
        "math_span.json",  # the opt-in text-layer math span tagger's vocabulary
        "table_verify.json",  # the optional false-table verifier (table_verify.py)
        "lm.npz",
        "lm_*.npz",
        *(MATH_FILES + MATH_OPTIONAL if math else ()),
    ]
    ignore = [MATH_STEP_STACKED] if math else [*MATH_FILES, *MATH_OPTIONAL, MATH_STEP_STACKED]
    return allow, ignore


def resolve_variant(variant: str = "default", math: bool | None = None) -> tuple[str, bool]:
    """Check ``variant`` and settle the ``math`` flag: (variant, math).

    ``math=None`` means on for ``variant="default"`` and off for ``"tiny"``,
    which ships no math models; asking for math with ``"tiny"`` raises
    ``ModelError``."""
    if variant not in VARIANTS:
        raise ValueError(
            f"unknown model variant {variant!r}; expected one of {', '.join(VARIANTS)}"
        )
    use_math = (variant != "tiny") if math is None else bool(math)
    if variant == "tiny" and use_math:
        raise ModelError(
            "variant='tiny' does not include math models (pass math=False or --no-math)"
        )
    return variant, use_math


def _parse_version(ver: str) -> tuple[int, ...]:
    """The leading numeric parts of a version string: "1.19.2rc1" -> (1, 19, 2)."""
    parts = []
    for tok in ver.split("."):
        digits = ""
        for ch in tok:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _check_tiny_ort() -> None:
    """Raise ModelError when onnxruntime is too old for tiny's opset-21 INT4 models."""
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001  (a missing runtime fails later, with its own message)
        return
    ver = getattr(ort, "__version__", "")
    parsed = _parse_version(ver)
    if parsed and parsed < MIN_TINY_ORT_VERSION:
        req = ".".join(str(x) for x in MIN_TINY_ORT_VERSION)
        raise ModelError(
            f"variant='tiny' uses opset-21 INT4 models and requires onnxruntime >= {req} "
            f"(installed: {ver})"
        )


def _check_folder_variant(p: Path, variant: str) -> None:
    """Raise ModelError when a local model folder holds the other variant's models."""
    default_only = [f for f in DEFAULT_ONLY_FILES if (p / f).exists()]
    if variant == "tiny" and default_only:
        raise ModelError(
            f"the model folder {p} holds the default models ({default_only[0]}), not the "
            "tiny ones; point at a tiny model folder, or leave out --variant tiny"
        )
    looks_tiny = all((p / f).exists() for f in TINY_FILES) and not default_only
    if variant == "default" and looks_tiny:
        raise ModelError(
            f"the model folder {p} holds the tiny models; pass --variant tiny "
            "(variant='tiny' in Python)"
        )


def model_dir(
    path: str | Path | None = None,
    revision: str | None = None,
    math: bool = False,
    variant: str = "default",
) -> Path:
    """Folder with det.onnx, rec.onnx, meta.json and usually order.onnx (and,
    with ``math``, the math models, which are downloaded only then).  A local
    folder without order.onnx works: reading order then falls back to
    XY-cut, with no layout labels.

    ``variant`` picks the repo and tag to download: ``"default"``
    (``HF_REPO`` at ``HF_REVISION``: multilingual, handwriting and math) or
    ``"tiny"`` (``HF_TINY_REPO`` at ``HF_TINY_REVISION``: under 1 MB, printed
    Latin OCR, layout and tables, no math; needs onnxruntime >= 1.19).
    ``revision`` overrides the tag, in the variant's repo.

    ``math`` here defaults to off (only ``load`` and the CLI turn it on by
    default); ``math=None`` means the variant's default, as in
    ``resolve_variant``.

    Order of lookup: ``path``, the INDRA_OCR_MODEL_DIR environment variable, then
    a download from the variant's repo.  Downloads are cached by huggingface_hub.  A local
    folder must hold the models of ``variant``."""
    variant, math = resolve_variant(variant, math=math)
    if variant == "tiny":
        _check_tiny_ort()
    path = path or os.environ.get("INDRA_OCR_MODEL_DIR")
    if path:
        p = Path(path).expanduser()
        _check_folder_variant(p, variant)
        missing = [f for f in FILES[:2] + FILES[3:] if not (p / f).exists()]
        if math:
            missing += [
                f
                for f in MATH_FILES
                if not (p / f).exists()
                and not (f == "math_dec_step_kv.onnx" and (p / MATH_STEP_STACKED).exists())
            ]
        if missing:
            raise ModelError(f"the model folder {p} lacks {', '.join(missing)}")
        return p
    from huggingface_hub import snapshot_download

    repo, rev = REPOS[variant], revision or VARIANTS[variant]
    allow, ignore = download_patterns(math)
    kw = dict(revision=rev, allow_patterns=allow, ignore_patterns=ignore)
    # The files this call must leave behind.  A cached snapshot can be partial:
    # a first run without math downloads no math models, and huggingface_hub
    # only notices on its own when the cache carries a tree index (it does not
    # for a cache built by an older version), so check the folder here.
    # Tiny is one small set of files, so a download of it must leave all of them.
    if variant == "tiny":
        need = TINY_FILES
    else:
        need = (*FILES[:2], "meta.json", *(MATH_FILES if math else ()))
    try:
        # A tag's files never change: a cached copy needs no network (and no
        # progress bar on every run).
        cached = Path(snapshot_download(repo, local_files_only=True, **kw))
        if all((cached / f).exists() for f in need):
            return cached
    except Exception:  # noqa: BLE001  (not cached yet)
        pass
    try:
        p = Path(snapshot_download(repo, **kw))
    except Exception as e:  # noqa: BLE001  (network, access, disk: one clear message)
        reason = (str(e).strip().splitlines() or [type(e).__name__])[0]
        raise ModelError(
            f"could not download the models from Hugging Face ({repo}, {rev}): "
            f"{type(e).__name__}: {reason[:200]}. Check the network connection, or "
            "point at a local model folder with --model-dir or INDRA_OCR_MODEL_DIR."
        ) from e
    missing = [f for f in need if not (p / f).exists()]
    if missing:
        raise ModelError(f"the model folder {p} lacks {', '.join(missing)}")
    return p
