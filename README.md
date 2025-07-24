# embedding-drift-watch

A small CLI/library for detecting embedding drift in RAG pipelines.

## The problem

Retrieval-augmented generation systems index a corpus once with a
particular embedding model, chunking strategy and preprocessing pipeline.
Over time any of those can change - a new embedding model version, a
different chunk size, a tweak to text cleaning - and the vectors already
stored in the vector database silently stop matching what a fresh
embedding pass would produce. Retrieval quality degrades, but nothing
raises an alarm until users notice bad answers.

## The solution

`embedding-drift-watch` keeps a small, fixed set of "canary" documents.
It embeds them once and stores the result as a baseline, together with
the exact provenance of how each vector was produced (model name and
version, chunking configuration, a hash of the preprocessed text, and a
timestamp). On demand, it re-embeds the same canaries and compares the
new vectors to the baseline using cosine distance and nearest-neighbor
stability. When the comparison crosses a threshold, it reports that the
corpus likely needs re-embedding - and the stored provenance makes it
possible to tell *why* the drift happened.
