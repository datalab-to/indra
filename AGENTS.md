# indra

Indra OCR turns PDFs and images into markdown, text, or JSON with boxes, on CPU with ONNX Runtime
and no PyTorch or GPU. Published to PyPI as `indra-ocr`; the models download from Hugging Face on the first run:
`datalab-to/indra-ocr` (the default models) or `datalab-to/indra-tiny` (`--variant tiny`). User documentation: [README.md](README.md).

## Layout

| Path | What it is |
| --- | --- |
| `indra_ocr/` | The library: the pipeline, the ONNX Runtime sessions and the pre- and post-processing |
| `indra_ocr/cli.py`, `indra_ocr/viewer.py` | The `indra-ocr` and `indra-ocr-viewer` entry points |
| `indra_ocr/models.py` | The model variants and the Hugging Face repo and tag each package version pins |
| `native/` | `indra-ocr-native`, the optional C++ kernels, built and tested by `native.yml` |
| `tests/` | CPU tests; they need no models and no network |
| `tools/check_hf_models.py` | Checks that the pinned Hugging Face tags exist and hold their files |
| `bench/` | The OmniParseBench runner |
| `docs/benchmarks.md` | Full benchmark results and throughput |
| `examples/`, `EXAMPLES.md` | Example scripts, a notebook and example outputs |

## Setup and checks

```bash
uv venv --python 3.12
uv pip install -e ".[test]"
uv run --no-sync pytest -q                         # what CI runs on every PR
uv run --no-sync python tools/check_hf_models.py   # needs network; run when you change a model pin
```

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md).
  Write PR descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- When you change a CLI flag, Python API or output format, update the README to match.
- Don't commit model weights, API keys, or sample documents you don't have the rights to share.
- `MODEL_CARD.md` is the source of the Hugging Face card. Edit it there, never on the Hub; a
  maintainer uploads it with the "Model card" workflow. When you change a tested version (a bound
  in `pyproject.toml` or the ONNX Runtime version), update the Tested versions tables in the README
  and `MODEL_CARD.md` in the same PR.
- The models run only inside the package. A new model set needs a new Hugging Face tag, pinned in
  `indra_ocr/models.py`; the tag must exist before the release that pins it.
- `native/` is a separate package with its own version, released by a `native-v*` tag. Its kernels
  must match the Python code they replace; the native tests compare them.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `release`: bump the version and write the changelog section.
