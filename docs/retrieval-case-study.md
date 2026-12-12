# Case study: inspecting retrieved evidence

**Question:** Can an offline index return the passage relevant to a refund question, and what happens when the collection cannot answer a different question?

Run this example on the semantic retrieval branch in [PR #2](https://github.com/ronitpahuja08/grounded-rag/pull/2):

```bash
python -m pip install -e .
python examples/retrieval_case_study.py
```

The example indexes two short **synthetic** policy excerpts, asks a refund question and an unrelated password question, and prints each top passage, its source and score. The first question shares terms with the refund passage. The second has no supporting document, but the current retriever still returns the highest-ranked available passage. Inspect that output as a failure case: a result is not proof of relevance.

The reported score is a normalized cosine similarity from the local token-hashing embedding. It is not a calibrated probability. The demo does not generate answers, verify citations, measure recall against a benchmark, or implement an insufficient-evidence threshold. Those are planned stages, not demonstrated results. Source labels in this example are synthetic metadata, not links to real policies.
