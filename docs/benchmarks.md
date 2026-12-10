# Benchmarks

The headline results for the current version are in the [README](../README.md#benchmarks). This page has the rest.

## Indra OCR 1.2.0

Full OmniParseBench (2,937 pages, 16,288 tests), run with the benchmark's own harness, Indra OCR adapter and scorer (omni-parse-bench 1.7.0, dataset commit `d70182b9`), default settings: auto mode, 200 dpi, page headers and footers kept. The headline is the mean of the text, tables and layout families.

| Version and settings | headline | text | tables | layout |
|---|---:|---:|---:|---:|
| **1.2.0, math enabled (default)** | **78.9** | **68.0** | 75.9 | 92.7 |
| 1.2.0, `--no-math` | 71.6 | 45.7 | **76.0** | **93.0** |
| 1.1.2, default | 71.4 | 62.6 | 59.6 | 92.1 |

Both 1.2.0 rows include the full test suite: disabling the math reader does not remove math-labelled tests. Against 1.1.2, most of the gain is in tables (+16.3) and text (+5.4). The OmniParseBench leaderboard lists an earlier Indra OCR run at 69.5; neither 0.3.2 nor 1.1.2 reproduces it with the current harness.

### Throughput, 1.2.0 against 1.1.2

Pages per second with the published method (one single-threaded worker per core, one page per task, OCR mode, the same 300 OmniParseBench pages), mean of 3 interleaved runs. Both versions ran in one container (34 CPUs, AMD EPYC family 25 model 1), not on the Genoa machine type of the historical table below, so compare the rows with each other only.

| version and settings | 4 cores | 8 cores | 16 cores | 32 cores |
|---|---:|---:|---:|---:|
| 1.1.2, default | 4.82 | 9.15 | 17.27 | 30.14 |
| 1.2.0, math enabled (default) | 3.77 | 7.21 | 13.15 | 20.82 |
| 1.2.0, `--no-math` | 4.43 | 8.31 | 15.88 | 25.79 |

Most of the extra time is the math reader, which reads the lines it flags as math; this page sample has many math-heavy pages. With `--no-math`, 1.2.0 has 8-14% lower throughput than 1.1.2, mainly from the new table structure model.

## Historical comparisons (Indra OCR 1.1.0)

The tables, charts and timing measurements below use 1.1.0 and its model set, with an earlier benchmark version (omni-parse-bench 1.0.0rc1, dataset revision `961c0f89`). They are kept because the other engines' runs saved only their per-test results and cannot be re-scored with the current version. Compare engines within one table, not across tables.

### OmniParseBench

[OmniParseBench](https://github.com/datalab-to/omni_parse_bench) has 16,288 pass/fail tests on 2,937 pages. The headline is the mean of the text, tables and layout families. All runs: x86, 4 vCPUs per engine, one page at a time, every engine on the same pages with the same scorer and its default settings.

<img src="../assets/benchmarks/speed_score.png" width="700px"/>

| engine | headline | text | tables | layout | median ms / page |
|---|---|---|---|---|---|
| Indra OCR (auto: text layer + OCR) | 66.7 | 46.7 | **61.1** | **92.2** | **212** |
| Indra OCR (OCR only)‡ | 61.2 | 40.7 | 52.7 | 90.3 | 344 |
| Indra OCR `--math` (auto) | **71.4** | **62.7** | 59.6 | 92.0 | 357 |
| PaddleOCR PP-OCRv6 small, text models only (RapidOCR) | – | 35.8 | 0.0 | – | 2,685 |
| PaddleOCR PP-StructureV3 (2,918 pages\*) | 58.4 | 55.6 | 47.8 | 71.7 | 40,958 |
| Tesseract 5 (our run, Latin model) | – | 19.3 | 0.0 | – | 5,496 |

- Indra OCR's accuracy comes from the benchmark's own Indra OCR adapter and scorer (omni-parse-bench 1.0.0rc1, dataset revision 961c0f89), as on the OmniParseBench leaderboard. ‡The OCR-only row and the other engines come from our runs of the same pages and scorer. The median ms column comes from the x86 run below.
- The PP-OCR text models and Tesseract output lines, not tables or layout blocks, so their table scores are 0 and their layout family is not scored.
- PP-StructureV3 is PaddleOCR's full document pipeline (layout, tables, formulas). Without `--math`, it reads text better than Indra OCR (55.6 vs 46.7). With `--math`, Indra OCR is ahead on text too (62.7). It takes about 190 times as long per page as Indra OCR's default mode. \*One of its 150 shards stalled for 6 hours on its first page, so its row leaves out 19 pages.
- Faster settings exist, but we did not score their accuracy. Tesseract with the `eng` model and 1 thread takes 3.4 s a page (6.1 s as run). PP-StructureV3 without formula, seal and chart recognition, unwarping and orientation, and with its mobile OCR models, takes 10.5 s a page. Indra OCR is still 16-50x faster per page.
- The OmniParseBench leaderboard's own Tesseract run scores 17.6 on text.
- Median latency varies by about 15% between runs of the same code, so compare engines within one run. The Indra OCR rows come from one run. The other engines ran earlier, on the same container type and pages.

**Chinese** (136 OmniParseBench Chinese tests): Indra OCR 64.0, PaddleOCR PP-OCRv5 mobile Chinese text models 65.4, PP-StructureV3 68.4.

### olmOCR-bench

Born-digital splits and old scans, our harness, 200 dpi:

| split | Indra OCR | Tesseract 4 |
|---|---|---|
| headers_footers | 91.2 | 35.5 |
| multi_column | 70.0 | 70.4 |
| long_tiny_text | 67.9 | 64.0 |
| table_tests | 60.5 | 1.0 |
| old_scans | 20.0 | 18.4 |

### Throughput

The CLI and `convert_many` run one single-threaded worker process per usable core, one page per task, so a single long PDF also uses every core. `--cores` limits it.

Pages per second on x86 (AMD EPYC 9004 Genoa, 34 cores, no GPU), on the same 300 OmniParseBench pages, with one single-threaded worker per core, OCR mode and default settings. The other engines ran once on the same machine type and pages.

| engine | 4 cores | 8 cores | 16 cores | 32 cores |
|---|---|---|---|---|
| Indra OCR | **6.2** | **11.9** | **23.7** | **43.9** |
| PaddleOCR PP-OCRv6 small, text models only (RapidOCR) | 0.65 | 1.24 | 2.42 | 4.28 |
| Tesseract 5 | 0.78 | 1.37 | 2.27 | 2.92 |
| PaddleOCR PP-StructureV3\* | ≤ 0.022 | ≤ 0.044 | ≤ 0.089 | ≤ 0.18 |

At 32 cores, Indra OCR is 10x PaddleOCR's PP-OCR text models and 15x Tesseract. \*PP-StructureV3 ran a time-capped subset of other OmniParseBench pages in an earlier run, so its numbers are upper bounds.

Throughput depends on the CPU: on other x86 container types we measured 25 to 51 pages per second at 32 cores.

Model loading and one warm-up page per worker are not timed.

## Reproducing

```shell
git clone https://github.com/datalab-to/indra.git && cd indra
pip install indra-ocr 'omni-parse-bench[benchmark]'
python bench/opb_indra.py --out runs/opb_auto --mode auto --procs 8
```

Each page runs in a single-threaded worker process, page headers and footers kept. `--mode ocr` gives the OCR-only row, `--math` the `--math` row, `--suites` scores only the listed suites, `--limit N` scores the first N pages, and `--models` points at a local model folder. The run writes `summary.json` (the benchmark's own summary, plus median and p90 ms per page) and `pages.jsonl` (per page: time, source, tests passed). The tables above come from our x86 harness, which gives each page 4 threads. This script gives each page one thread, so its times differ, and its scores can differ by a few tenths of a point.
