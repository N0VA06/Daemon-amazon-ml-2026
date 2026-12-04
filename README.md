# Business Entity Resolution

A high-precision, multi-stage entity resolution pipeline built to match **1.73M reference businesses** against **10M noisy records** across the US, India, and France—achieving **0.98 public-leaderboard Macro F0.5 (98% accuracy)** and **97% holdout retrieval recall**.

| Metric | Result |
| --- | --- |
| **Public Leaderboard Macro F0.5** | **0.98** (98% accuracy) |
| **Holdout Candidate Recall** | **97%** |
| **Scale** | 1.73M reference entities × 10M noisy records |
| **Zero-Shot Generalization** | France (15% of test set, zero training labels) |

---

## Problem Statement

**Source 1 (S1)** is a deduplicated reference catalog. For every S1 entity, the pipeline identifies all matching records in **Source 2 (S2)** and **Source 3 (S3)** (zero, one, or many).

* **Evaluation Metric:** Macro **F0.5** across all S1 entities, including singletons (predicting an empty list for a true singleton scores `1.0`).
* **Zero-Shot Constraint:** Country is an open string; the test set includes **France**, which has no labeled examples in training.
* **Data Constraints:** No external registries, geocoders, or scraped lists. All TSVs are read strictly as strings (`sep="\t", dtype=str, keep_default_na=False`).

### Output Specification

| File | Columns | Rules |
| --- | --- | --- |
| `output/matching_results.tsv` | `source1_entity_id`, `matched_entity_ids` | One row per test S1; empty list = singleton; S2/S3 IDs only; no duplicates |
| `output/candidate_pairs.tsv` | `source1_entity_id`, `candidate_entity_ids` | Exact candidate set scored by the matcher (`matches ⊆ candidates`) |

---

## Methodology

The pipeline is structured as a five-stage funnel designed to maximize recall early and precision at the decision boundary:

1. **Normalization & Multi-Modal Blocking (97% Recall)**
   Raw business names, addresses, and metadata are normalized in parallel across CPUs. Candidate pairs are retrieved by taking the union of **TF-IDF**, **FAISS** vector search over a **fine-tuned multilingual Jina sentence-embedding model**, and exact/fuzzy blocking keys.
2. **Stage-1 Scoring: GBDT Ensemble**
   Retrieved candidate pairs are scored using **56 engineered similarity features** (lexical, phonetic, token-overlap, and embedding distances) across a three-model gradient-boosting ensemble: **LightGBM**, **XGBoost**, and **CatBoost**.
3. **Neural Reranking: Transformer Ensemble**
   The top-N hardest and highest-scoring candidates are reranked using fine-tuned **Jina** and **Qwen3-Reranker-0.6B** cross-encoder transformers to capture nuanced semantic and multilingual equivalence.
4. **Stage-2 Stacking & Expected-F0.5 Decoding**
   A stage-2 meta-stacker calibrates and combines probabilities from the GBDT ensemble and transformer rerankers. One-to-one structural constraints and an **expected-F0.5 decoder** then select the optimal match set per S1 entity—explicitly optimizing for precision and singleton accuracy.
5. **Zero-Shot Handling for France**
   Because France makes up 15% of the test set with no training labels, cross-lingual representations were paired with targeted error analysis and **rule-based decoy vetoes** (validated on held-out training data) to suppress false positives without hurting recall.

---

## Project Layout

Run all commands from `student_resource/` (the root containing `dataset/`, `src/`, `configs/`, and `utils/`). Keep `dataset/` in its shipped layout and do not commit the TSV files:

```text
student_resource/
├── configs/
├── dataset/
│   ├── train/
│   │   ├── train_source{1,2,3}.tsv
│   │   └── train_ground_truth.tsv
│   └── test/
│       └── test_source{1,2,3}.tsv
├── output/
├── src/
└── utils/
