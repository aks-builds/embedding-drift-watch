<div align="center">

# 🧭 embedding-drift-watch

**Detect embedding drift in RAG pipelines using canary documents and provenance-tracked baselines — entirely offline.**

[![CI](https://github.com/aks-builds/embedding-drift-watch/actions/workflows/ci.yml/badge.svg)](https://github.com/aks-builds/embedding-drift-watch/actions/workflows/ci.yml)
[![CodeQL](https://github.com/aks-builds/embedding-drift-watch/actions/workflows/codeql.yml/badge.svg)](https://github.com/aks-builds/embedding-drift-watch/actions/workflows/codeql.yml)
[![GitHub release](https://img.shields.io/github/v/release/aks-builds/embedding-drift-watch)](https://github.com/aks-builds/embedding-drift-watch/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

<p align="center">
  <img src="docs/cli-demo.png" alt="edw init-baseline followed by edw check --summary, showing status: ok" width="720">
</p>

<p align="center">
  <em>A real capture of <code>edw init-baseline</code> and <code>edw check --summary</code> run against this repo's own example canary set in <code>examples/canary/</code>.</em>
</p>

<p align="center">
  <img src="docs/how-it-works.png" width="900" alt="How embedding-drift-watch works: canary docs are chunked and embedded offline, saved as a provenance-tracked baseline, then re-embedded and compared on later runs to gate on drift status" />
</p>

## Contents

- [Why embedding-drift-watch](#why-embedding-drift-watch)
- [Installation](#installation)
- [Embedding without a network call](#embedding-without-a-network-call)
- [Provenance](#provenance)
- [Canary documents](#canary-documents)
- [Inspecting a baseline](#inspecting-a-baseline)
- [Drift metrics](#drift-metrics)
- [CLI usage](#cli-usage)
- [Tracing the cause of drift](#tracing-the-cause-of-drift)
- [Configuration](#configuration)
- [FAQ](#faq)
- [Architecture](#architecture)
- [Performance and metric choice](#performance-and-metric-choice)
- [Real test run](#real-test-run)
- [Example data used in this README](#example-data-used-in-this-readme)
- [Contributing](#contributing)
- [License](#license)
- [Tags](#tags)

## Why embedding-drift-watch

Retrieval-augmented generation systems index a corpus once with a
particular embedding model, chunking strategy and preprocessing pipeline.
Over time any of those can change - a new embedding model version, a
different chunk size, a tweak to text cleaning - and the vectors already
stored in the vector database silently stop matching what a fresh
embedding pass would produce. Retrieval quality degrades, but nothing
raises an alarm until users notice bad answers.

`embedding-drift-watch` keeps a small, fixed set of "canary" documents.
It embeds them once and stores the result as a baseline, together with
the exact provenance of how each vector was produced (model name and
version, chunking configuration, a hash of the preprocessed text, and a
timestamp). On demand, it re-embeds the same canaries and compares the
new vectors to the baseline using cosine distance and nearest-neighbor
stability. When the comparison crosses a threshold, it reports that the
corpus likely needs re-embedding - and the stored provenance makes it
possible to tell *why* the drift happened.

## Installation

```bash
git clone https://github.com/aks-builds/embedding-drift-watch
cd embedding-drift-watch
pip install -e ".[test]"
```

## Embedding without a network call

There is no bundled embedding model and no API key. `HashingEmbedder` is a
deterministic char-ngram hashing-trick vectorizer built on `numpy`, so the
whole tool runs fully offline and produces identical vectors for identical
input every time:

```python
from embedding_drift_watch.embedder import EmbedderConfig, HashingEmbedder

embedder = HashingEmbedder(EmbedderConfig(dims=256, ngram_size=3))
vector = embedder.embed("some document text")
```

## Provenance

Every vector this tool stores is paired with a `Provenance` record capturing
the embedder name/version, the chunking configuration used, a hash of the
exact preprocessed text, and a timestamp - so when drift shows up later,
there is enough information stored alongside the vectors to explain why.

## Canary documents

A canary set is loaded from either a directory of `.txt` files or a
`.jsonl` file with `{"id": ..., "text": ...}` records per line:

```python
from embedding_drift_watch.canary import CanarySet

canary = CanarySet.from_directory("examples/canary")
```

See `examples/canary/` and `examples/run_example.py` in this repository for
a small, runnable set of canary documents.

Try it:

```bash
python examples/run_example.py
```

## Inspecting a baseline

`BaselineStore.export_csv` writes a small CSV summary (doc id, embedder
name/version, preprocessing hash) so a baseline can be inspected without
writing any code:

```python
from embedding_drift_watch.baseline import BaselineStore

store = BaselineStore.load("baseline")
store.export_csv("baseline.csv")
```

The first line is a `# N canary docs` comment, followed by a normal CSV
header and one row per canary document.

## Drift metrics

For each canary document, `compare_to_baseline` computes the cosine
distance between its baseline vector and its freshly re-embedded vector,
and combines that with `nn_stability` - the average Jaccard similarity of
each document's top-k nearest neighbors, baseline vs fresh. A `DriftReport`
aggregates both signals into a `status` (`ok` / `warn` / `critical`) and a
single `drift_score` between 0 and 100.

## CLI usage

```bash
pip install -e .

edw init-baseline --canary examples/canary --baseline baseline/
edw check --canary examples/canary --baseline baseline/
edw check --canary examples/canary --baseline baseline/ --output json
```

`edw check` exits with status code `1` when drift is detected (`warn` or
`critical`), which makes it easy to wire into CI as a re-embedding gate.

A full walkthrough, start to finish:

```bash
pip install -e .

# 1. Create a baseline the first time you index your corpus.
edw init-baseline --canary examples/canary --baseline baseline/

# 2. Later - after a model upgrade, a re-chunk, or just on a schedule -
#    check whether the canaries have drifted.
edw check --canary examples/canary --baseline baseline/ --summary

# 3. If the check says re-embedding is warranted, refresh the baseline.
edw update-baseline --canary examples/canary --baseline baseline/
```

## Tracing the cause of drift

`diff_provenance` compares two provenance records and explains what
actually changed - a new embedder version, a different chunk config, or
just different source text - so a `warn`/`critical` status is not a dead
end:

```python
from embedding_drift_watch.provenance import diff_provenance

print(diff_provenance(old_record, new_record))
# ["model version changed: 1 -> 2"]
```

## Configuration

- `EmbedderConfig(dims, ngram_size, name, version)` controls the embedding
  space. Changing any of these changes the vectors produced, and is
  recorded in each vector's provenance.
- `ChunkConfig(size, overlap, unit)` controls how documents are split
  before embedding. `unit` is `"char"` or `"word"`.

## FAQ

**Does this need internet access or an API key?** No. `HashingEmbedder`
is a deterministic, offline hashing-trick vectorizer, so every command in
this README runs without any network calls.

**Can I use a real embedding model instead?** Yes - anything that can
produce a numpy vector for a string can be dropped in as a replacement
for `HashingEmbedder`; the rest of the pipeline (chunking, provenance,
baseline storage, drift comparison) does not depend on how vectors are
produced.

## Architecture

```
canary docs --chunk_text--> chunks --HashingEmbedder--> vectors
                                              |
                                              v
                                   Provenance.create (per chunk)
                                              |
                                              v
                                    BaselineStore.save (first run)
                                              |
                          (later run) --------+
                                              v
                                    BaselineStore.load
                                              |
                                              v
                         compare_to_baseline --> DriftReport
```

Simulate drift end-to-end:

```bash
python examples/simulate_drift.py
```

## Performance and metric choice

`HashingEmbedder` caches per-instance results, so repeated `check` runs
against the same canary text avoid recomputing hashes. Pass
`use_cache=False` (or `--no-cache` on the CLI) to disable this if you are
benchmarking raw embedding throughput.

`compare_to_baseline(..., metric="cosine" | "euclidean")` selects the
per-document distance metric; cosine distance (the default) is scale
invariant, while Euclidean distance also reflects magnitude changes.

## Real test run

A real, passing `pytest -q` run against this repository:

![pytest -q output, 97 passed](docs/test-run.png)

## Example data used in this README

The hero screenshot above ran against the real canary fixtures committed
in `examples/canary/`. Here is `doc1.txt`, one of the three small mock
documents used as the canary set for that run:

```text
Retrieval augmented generation combines a language model with an external
knowledge store. When the store's embeddings drift from the model that
indexed them, retrieval quality degrades silently.
```

## Contributing

This is a small, deliberately self-contained project (stdlib + numpy
only). Issues and pull requests are welcome - please include a test for
any behavior change, and run `pytest -q` before opening a PR.

## License

MIT - see [LICENSE](LICENSE).

## Tags

`python` `rag` `embeddings` `drift-detection` `vector-search` `mlops` `llm-tooling`
