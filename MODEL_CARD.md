---
license: other
license_name: datalab-openrail-m
license_link: LICENSE
library_name: onnxruntime
pipeline_tag: image-to-text
tags:
  - ocr
  - onnx
  - cpu
  - layout
  - tables
  - document-parsing
---

<!--
  The model card of https://huggingface.co/datalab-to/indra-ocr. Its source is MODEL_CARD.md in
  https://github.com/datalab-to/indra; edit it there. The "Model card" workflow uploads it as README.md.
-->

<p align="center">
  <img src="assets/datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Indra OCR</h1>
<p align="center">
  <a href="https://github.com/datalab-to/indra"><img src="https://img.shields.io/badge/GitHub-indra-black?logo=github" alt="GitHub"></a>
  <a href="https://pypi.org/project/indra-ocr/"><img src="https://img.shields.io/pypi/v/indra-ocr" alt="PyPI"></a>
  <a href="https://www.datalab.to/pricing?utm_source=hf-indra-ocr&utm_medium=model-card"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=hf-indra-ocr&utm_medium=model-card"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
</p>

Indra OCR turns PDFs and images into markdown, text, or JSON with boxes, on CPU with ONNX Runtime
and no PyTorch or GPU. Small ONNX models detect lines, read them with a recognizer for each script
group, find the layout and reading order, and read tables and math. It reads 80+ languages,
handwriting, and pages at any angle.

## Intended use

- **For:** scanned and digital documents on CPU: PDF pages, forms, papers, books, letters and
  tables, where speed and cost matter.
- **Not for:** photos and natural scenes. Handwriting, complex tables and degraded scans remain
  difficult. For the hardest documents or large volumes, use the hosted
  [Datalab API](https://www.datalab.to/?utm_source=hf-indra-ocr&utm_medium=model-card).

## Quickstart

The models run inside the [`indra-ocr`](https://github.com/datalab-to/indra) package, which
downloads them from this repository on the first run:

```shell
pip install indra-ocr
indra-ocr paper.pdf                    # markdown to stdout
indra-ocr scan.png --format json       # lines, boxes, layout blocks, confidences
```

```python
import indra_ocr

conv = indra_ocr.load(threads=4)
for i, page in conv.convert("paper.pdf"):
    print(page.markdown)
```

The files here are separate ONNX models (detection, recognizers, reading order, orientation, tables,
math) that run only inside the package, which wires them into one pipeline with its own pre- and
post-processing.

## Variants

Each variant is a tag of a Hugging Face repository. Each package version pins its tags, so an
upgrade never changes the models under an installed version.

| Variant | Repository and tag | Download | What it reads |
|---|---|---:|---|
| `default` | this repository, `v1.2.0` | about 114 MB | 80+ languages, handwriting, math as LaTeX, layout, tables |
| `tiny` | [`datalab-to/indra-tiny`](https://huggingface.co/datalab-to/indra-tiny), `v1` | under 1 MB | Printed Latin-script text, orientation, layout, reading order, tables |

```shell
indra-ocr paper.pdf --variant tiny
```

The `tiny` variant's model weights, 6 ONNX models, total 975 KB. It has no math, handwriting or
non-Latin OCR (digital PDF text layers still work in any script), and it needs
`onnxruntime >= 1.19`, because three of its models use opset-21 INT4 weights. Its weights are in
their own repository, [`datalab-to/indra-tiny`](https://huggingface.co/datalab-to/indra-tiny),
under Apache 2.0. (`indra-ocr` 1.3.0 downloads the same files from this repository's `tiny-v1` tag.)

## Tested versions

| | Tested |
|---|---|
| Python | 3.10 to 3.13 |
| Platforms | Linux (x86_64, aarch64), macOS (Apple silicon) |
| ONNX Runtime | the latest release (1.32 as of `indra-ocr` 1.3.0); `tiny` needs 1.19 or later |

## Benchmarks

Full [OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench) (omni-parse-bench
1.7.0, 2,937 pages, 16,288 tests), `default` variant, default settings except that page headers and footers are kept. The headline is the mean of
the text, tables and layout families.

| | Headline | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| **1.2.0, math enabled (default)** | **78.9** | **68.0** | 75.9 | 92.7 |
| 1.2.0, `--no-math` | 71.6 | 45.7 | **76.0** | **93.0** |

Disabling the math reader does not filter math-labelled tests. The evaluation results this page
shows next to the card (78.2 headline) come from OmniParseBench v1.0 graded with omni-parse-bench
1.10.6, a newer scorer, with per-test verdicts in the dataset. On the full OmniParseBench with an
earlier benchmark version (1.0.0rc1, 2,937 pages, none used in training, math off), `tiny` scores
66.9 overall; that number isn't comparable with the table above. Throughput, comparisons with other engines and how to reproduce
them: [benchmarks](https://github.com/datalab-to/indra/blob/main/docs/benchmarks.md).

## License

The default Indra OCR model weights in this repository use a modified OpenRAIL-M license ([LICENSE](LICENSE)): free for research,
personal use, and startups under $5M in funding or revenue, and not for use that competes with the
Datalab API. For broader commercial licensing, see our
[pricing page](https://www.datalab.to/pricing?utm_source=hf-indra-ocr&utm_medium=model-card).
The one exception is the [Indra Tiny](https://huggingface.co/datalab-to/indra-tiny) variant, whose
model weights are Apache 2.0. The `indra-ocr` code is Apache 2.0.

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=hf-indra-ocr&utm_medium=model-card)
for questions and release news. Changes to the Datalab platform are in the
[changelog](https://docs.datalab.to/platform/changelog). Report bugs in
[GitHub issues](https://github.com/datalab-to/indra/issues).
