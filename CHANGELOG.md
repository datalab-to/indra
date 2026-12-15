# Changelog

## 1.3.1 - 2026-12-15

Changed:

- The `tiny` variant's weights are now under the Apache 2.0 license, like the code, in their own Hugging Face repository: `--variant tiny` downloads the `v1` tag of [`datalab-to/indra-tiny`](https://huggingface.co/datalab-to/indra-tiny). The files are byte-identical to the `tiny-v1` tag that 1.3.0 downloads, so the output doesn't change. The default models are unchanged: `datalab-to/indra-ocr` at `v1.2.0`, under the modified OpenRAIL-M license.
- An existing cache of the tiny models is not reused: the first `--variant tiny` run after upgrading downloads the 8 files (about 1 MB) again. If you run offline (`HF_HUB_OFFLINE=1`) with the 1.3.0 tiny cache, run `--variant tiny` once online first, or point `--model-dir` at the 1.3.0 snapshot (`~/.cache/huggingface/hub/models--datalab-to--indra-ocr/snapshots/<commit>/`): the files are identical.

## 1.3.0 - 2026-12-15

- New `tiny` model variant: `--variant tiny` or `load(variant="tiny")`. Its model weights are under 1 MB (6 ONNX models, 975 KB) and cover printed Latin-script OCR, page orientation and skew, layout, reading order, and tables. It has no math, handwriting, or non-Latin OCR; `math` defaults to off for it, and asking for math raises an error.
- `tiny` downloads the `tiny-v1` tag of `datalab-to/indra-ocr` and needs `onnxruntime` 1.19 or later (three of its models use opset-21 INT4 weights); an older version raises a clear error.
- The default variant is unchanged: same code path and the same `v1.2.0` models.
- `load(math=...)` now defaults to `None`, meaning on for the default variant and off for `tiny`.

## 1.2.0 - 2026-11-24

- Math recognition is now on by default. Use `--no-math` or `load(math=False)` for the previous opt-out behavior.
- New math reader, inline formula spans in non-Latin text, and learned read/accept gates. Surrounding prose keeps the text reader's characters and accents.
- Faster formula decoding, with the same output.
- Better table structure: learned cell relations, section and unit rows, and leader-dot handling. A false-table verifier reduces charts and prose emitted as tables.
- Table structure also reads row, column and header separator maps from a small new model (`tsr_split.onnx`, about 1.5 MB).
- A small new model (`tsr_refine.onnx`, about 0.5 MB) refines which table words are header words and which words sit outside the table.
- The printed-text and handwriting recognizers are retrained.
- Layout models see line thumbnails, improving block grouping and reading order.
- Better legacy PDF handling, including missing glyph runs, symbol fonts that encode minus/plus-minus as digits, and spaced superscripts.
- Check confident half-turn predictions against line readings, reducing upside-down Indic output. Large drawings can use tiled detection; turned text has an optional extra pass.
- Optional word boxes through `load(words=True)` or `--format json --words`.
- Retains Windows UTF-8 model metadata, narrow-crop padding, partial-cache repair, and bounded CUDA arena fixes.
- Models target `datalab-to/indra-ocr` at `v1.2.0`. Code remains Apache-2.0; the model license is included in `MODEL_LICENSE`. From 1.2.0, the free commercial use threshold for the model weights is $5M in revenue or funding (it was $20M). The README's License section shows which license covers the code and which covers the model weights ([#37](https://github.com/datalab-to/indra/issues/37)).
- Full OmniParseBench (omni-parse-bench 1.7.0, the benchmark's own harness and scorer): 78.9 with math enabled, 71.6 with math disabled (1.1.2: 71.4). All 2,937 pages and 16,288 tests are included.
- The handwriting language model (`lm.npz`) is rebuilt. Handwriting scores change by less than 0.01 (on a 0 to 1 scale).

## 1.1.2 - 2026-10-20

Same models (Hugging Face tag `v1.1.0`).

- **PDFs with legacy-font text layers.** Many Hindi PDFs use legacy fonts (Kruti Dev, DevLys), whose text layer stores Latin codes in place of Devanagari, so Indra read them as Latin garbage. Before trusting a text layer, Indra now checks the script of a few of its lines against the line images; when the layer is Latin while the page shows another script, OCR reads the page. On such Hindi pages, word accuracy goes from 0.01-0.20 to 0.85-0.89. The same check covers other legacy fonts, such as Bijoy for Bangla. It adds about 5 ms per text-layer page.

## 1.1.1 - 2026-10-19

Same models (Hugging Face tag `v1.1.0`).

- **Right-to-left text layers in visual order** ([#11](https://github.com/datalab-to/indra/issues/11)). Some PDF producers, Chrome among them, store Arabic-script letters partly in visual order, so their text layer read letter-reversed, with spaces inside words. Such a layer is no longer trusted, and OCR reads the page instead. On Chrome-printed Wikipedia pages, word recall goes from 0.17 to 1.00 (Arabic), 0.25 to 0.89 (Persian), 0.22 to 0.95 (Pashto) and 0.28 to 0.98 (Urdu). Hebrew and Yiddish layers in logical order still read as text.
- A right-to-left page is no longer mistaken for vertical writing.
- `examples/quickstart.ipynb` downloads two sample pages (`examples/samples/`) when you have no `scan.png` or `equations.png`, so it runs as is (also in Colab).

## 1.1.0 - 2026-10-19

Models from Hugging Face tag `v1.1.0`. On OmniParseBench (the benchmark's own harness), the headline goes from 62.3 to 66.7, and from 67.0 to 71.4 with `--math`. Handwriting tests 8.3% -> 25.2%, rotated pages 25.3% -> 50.3%, tables 56.3 -> 61.1.

- **Handwriting.** The line detector and the Latin recognizer are trained on real handwritten and filled-form pages.
- **80+ languages on scans.** New recognizers for Chinese, Japanese and Korean; for right-to-left scripts (Arabic, Persian, Urdu, Pashto, Hebrew); and for other scripts (the Indic scripts, Thai, Lao, Khmer, Myanmar, Sinhala, Georgian, Armenian, Ethiopic). A line classifier sends each line to its recognizer, and n-gram language models re-read unsure lines. The Latin recognizer adds the letters of Hausa, Fula, Akan, Azerbaijani and Uzbek and the tone marks of Vietnamese and Yoruba.
- **Pages at any angle.** Tilts up to 45 degrees are straightened, and the orientation model is trained on real turned scans. A sideways table in a PDF's text layer reads upright, and a page turned by its PDF `/Rotate` reads its text layer in order.
- **Light text on dark ground** (slides, dark table headers) reads.
- **Chinese layout.** Chinese text blocks are no longer mistaken for tables.
- **Examples.** `examples/ocr_image.py` (one image file to markdown, text or JSON) and `examples/quickstart.ipynb`.
- `--max-pages` rejects a negative value.
- The default model download is about 76 MB (was 18 MB): 30 MB of networks and 46 MB of language models.
- Speed: about 44 pages per second on 32 x86 cores, and about 16% more time per page than 0.3.2, for the extra work on each OCR page.

## 0.3.2 - 2026-10-15

- Models from Hugging Face tag `v3.1.1`: the same models as `v3.1`, plus
  `config.json` (the file the Hub counts downloads by) and `model.safetensors`
  (the recognizer's weights, for the Hub's parameter count; never downloaded).
- A cached model folder is checked against the Hub at most once a day
  (`CHECK_EVERY_S`); the other runs use the cache with no network, and a
  failed check (offline) keeps the cached models.

## 0.3.1 - 2026-10-13

- A model download that fails (no network, no access) or a model folder with
  missing files raises `indra_ocr.ModelError` with one clear message; the CLI
  and the viewer print it as one line and exit with 1.
- `--version` for `indra-ocr` and `indra-ocr-viewer`.
- `page.skew` is rounded to 0.01 degree.
- Project links on PyPI, and absolute image URLs in the PyPI description, so
  its images show there.
- README: install from PyPI (`pip install indra-ocr`); a Limitations section
  that leads with complex tables, handwriting and scripts outside the OCR list.

## 0.3.0 - 2026-10-13

Models v3 (Hugging Face `datalab-to/indra-ocr`, tag `v3`; `v3.1` adds the math models).

- **Viewer.** A Datalab-styled page with the pipeline options in the page
  (source, math, headers and footers, reading order, OCR inside images, dpi,
  page limit), show/hide for lines, blocks, block labels and reading order, and
  tabs for the rendered markdown, its source, the lines and the JSON.
- `convert_many` no longer hangs when its worker processes cannot start (with
  the spawn start method, code not under `if __name__ == "__main__":`, or code
  from stdin): it warns and reads the remaining inputs in the calling process.
- **Math (opt-in).** `--math` / `load(math=True)`: a line classifier
  (`mathcls.onnx`) and a math recognizer (`math_enc` / `math_dec_init` /
  `math_dec_step.onnx`, attention decoder with cached keys and values) write
  lines with math as text with inline LaTeX. A reading replaces a line only
  with math in it and a mean token probability of 0.9 or more. Omni Parse
  Bench: headline 62.1 -> 66.8, text 41.4 -> 57.5, math tests 14.3 -> 56.5,
  tables 56.4 -> 54.8; median page ~210 -> ~360 ms (x86, 4 cores, auto mode).
  Off by default; the math models download only when it is on.

- **Orientation.** `orient.onnx` turns a page that is turned by a quarter or
  half turn upright before detection (`page.rotation`). A turn needs at least
  95% from the model. Omni Parse Bench: rotated content 3.5% -> 24.3%.
- **All cores.** The CLI and the new `indra_ocr.convert_many` run one
  single-threaded worker process per usable core, one page per task (a single
  PDF too); `--cores` limits them. 40 documents: 30.0 s on 1 core, 8.7 s on 4,
  2.8 s on 16 (one process with ORT threads gained at most 1.2x beyond 4
  cores). The CLI's `--threads` is now an alias of `--cores`.
- **Deskew.** A page tilted by up to 5 degrees is straightened before
  detection (`page.skew`, about 8 ms a page); boxes are mapped back to the
  page as turned. Omni Parse Bench rotation_skew suite: 60.0 -> 76.4.
- **Low-confidence lines get no text.** A recognized line under 0.5 mean
  confidence (empty form fields, checkboxes, rules read as "-", "I", "1")
  keeps its box but no text.
- **Orientation from a broken text layer.** A PDF page OCR'd for a broken font
  map is not turned when its glyphs run upright (orient.onnx turns about half
  of upright Arabic and Hebrew pages).
- **CJK markdown.** Lines of Chinese or Japanese join without a space; a
  bullet detected as its own line starts a list item.
- Table cells escape only `&`, `<` and `>` (no `&#x27;`).
- **Text inside diagrams and charts.** The detector finds 51% of the text
  inside pictures (12.5% before).
- **Right-to-left text layers.** Runs in a right-to-left line are ordered right
  to left.
- **OCR only where it can read.** A text layer in a script the recognizer
  cannot read is kept even when a trust check fails (not for broken font
  maps), and empty lines on such pages are not OCR'd into junk.
- **Layout blocks.** `page.blocks` lists the layout blocks (label, box, text)
  in reading order; the CLI's JSON output includes them.
- **`--keep-furniture`** keeps page headers and footers in the markdown.
- **Optional models:** `script.onnx` + `rec_cjk.onnx` route lines with Chinese
  characters to a Chinese recognizer; `mask.onnx` (CenterMask) masks
  neighbouring lines before recognition. Both run only when present.
- `bench/opb_indra.py`: Omni Parse Bench runner.
- **Robust inputs** (release test: 4,340 benchmark pages, 1,177 documents with
  16,017 pages, 37 edge cases): the file type comes from the file's bytes;
  multi-page TIFFs give every page; pages above 100 MP render at a lower dpi;
  unreadable, corrupt or password-protected files raise `InputError`
  (`password=` / `--password`); a page that fails gives an empty page with
  `source == "error"` instead of ending the document; the CLI continues past
  failed files and exits 1. Text outside a PDF's crop box is not read.
- **Faster on dense pages:** reading-order clustering is O(n^2) instead of
  O(n^3) (a 1,984-line page: 53 s -> 0.45 s).
- **Bounded memory:** ONNX Runtime's CPU arena is off (it grew without bound
  on changing batch shapes; a 40-page large scan: 4.9 GB -> 1.4 GB).

## 0.2.0

Models v2. Blocks and table heads from average-linkage
clustering.

## 0.1.0

First package: ONNX pipeline, PDF text-layer mode, CLI, viewer.
