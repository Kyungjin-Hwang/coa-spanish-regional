# CoA-Spanish-Regional

**Do LLMs Speak Your Spanish? A Chain-of-Agents Approach to Regional Variation in Spanish**

Kyungjin Hwang — Korea University

This repository contains the lexical resources, preference rules, and evaluation scripts accompanying the paper submitted to *Language Resources and Evaluation* (Springer Nature).

---

## Repository Structure

```
coa-spanish-regional/
├── data/
│   ├── prefer_map.yaml                # Regional preference map (350+ entries)
│   ├── rules.yml                      # Ban / prefer / soft-ban rules per region
│   ├── lexicon_combined.json          # Regional dialect lexicon (original, 658 AR entries)
│   ├── lexicon_combined_cleaned.json  # Cleaned lexicon (3 erroneous AR entries removed; 655 AR entries)
│   ├── multiturn_sessions.jsonl       # 250 multi-turn dialogue sessions (50 per region, 3–5 turns)
│   ├── multiturn_outputs.jsonl        # Model outputs for all sessions and systems (B1, CoA-S/R/H)
│   └── b1_reranker_outputs.jsonl      # Outputs for the B1+reranker ablation control (250 sessions)
├── scripts/
│   ├── coa_agents.py                  # CoA agent implementations (Planner, Retriever, Generator, Auditor)
│   ├── collect_to_eval_csv.py         # Aggregates evaluation outputs into reports/test_eval.csv (Table 3 & 4)
│   ├── dialect_runtime.py             # Rules loading, auditor scoring, hard constraints
│   ├── make_multiturn_sessions_gpt.py # Multi-turn session generation
│   ├── my_llm_client.py               # LLM API wrapper
│   ├── quality_heuristics.py          # Quality scoring heuristics
│   ├── run_b1_reranker.py             # B1+reranker ablation control script (n=6 candidates)
│   ├── run_baseline_b1.py             # Baseline (B1) evaluation
│   ├── run_coa.py                     # Main CoA pipeline execution (single-utterance)
│   ├── score_multiturn_consistency.py # Session Target Share scoring (Table 6 reproduction)
│   └── tag_lexicon.py                 # Lexicon loading, indexing, and text matching
├── evaluation/
│   ├── eval_multiturn_consistency.py  # Session Target Share Mean computation
│   ├── flatten_multiturn.py           # Convert nested output format to flat JSONL
│   ├── run_multiturn_eval.py          # Multi-turn dialogue evaluation
│   └── score_multiturn_consistency.py # Mirror of scoring script
├── LICENSE                            # CC BY 4.0
└── README.md
```

## Data

### `prefer_map.yaml`

A regional dialect preference map with 350+ entries covering five major Spanish varieties:

| Code | Variety |
|------|---------|
| ES   | Peninsular Spanish (Spain) |
| MX   | Mexican Spanish |
| AR   | Rioplatense Spanish (Argentina) |
| CL   | Chilean Spanish |
| PE   | Peruvian Spanish |

Each entry maps a canonical Spanish headword to region-specific preferred forms, register labels, and usage notes. This file drives the Planner and Retriever agents in the CoA pipeline and supplies the Auditor's rule-based regional alignment heuristic.

**Example entry:**

```yaml
ordenador:
  gloss: "computer"
  variants:
    ES: { form: ordenador, register: standard }
    MX: { form: computadora, register: standard }
    AR: { form: computadora, register: standard }
    CL: { form: computador, register: standard }
    PE: { form: computadora, register: standard }
```

### `rules.yml`
Ban, prefer, and soft-ban constraints for each region, consumed by the Auditor agent.

### `lexicon_combined.json`
Original regional dialect lexicon (350+ lemmas, 658 AR entries). Retained for transparency and archival comparison.

### `lexicon_combined_cleaned.json`
Cleaned regional dialect lexicon with 3 erroneous Argentine (AR) entries removed (`lemma='a'`, `forms=['a', 'as']`; AR 658 → 655). As reported in **Section 3.1** of the paper, all lexicon-based precision and multi-turn consistency metrics (**Tables 3, 4, and 6**) are computed using this cleaned file.

> **Note on Regional Alignment (RA) vs. Lexicon-Based Metrics:**  
> In the manuscript (**Table 3**), **Regional Alignment (RA)**, **Quality Score**, and **Soft-ban Violation Rate** are computed from `prefer_map.yaml` and `rules.yml` (via the Auditor's `classify_region_rule()`), rather than from `lexicon_combined.json`. Consequently, these three metrics are unaffected by cleaning `lexicon_combined.json`. By contrast, **Lexicon Precision (Tables 3–4)** and **Session Target Share Mean (Table 6)** are computed against `lexicon_combined_cleaned.json`. An earlier version of `run_baseline_b1.py` classified regions by matching outputs against `lexicon_combined.json` (which was sensitive to the erroneous AR `lemma='a'` entries); all released scripts now reference the cleaned lexicon (`data/lexicon_combined_cleaned.json`) and align with the manuscript's metric definitions.

### `multiturn_sessions.jsonl`
250 GPT-4o-generated multi-turn dialogue sessions (50 per region), each containing a system prompt and **3–5 turns** of user–assistant interaction.

### `multiturn_outputs.jsonl` & `b1_reranker_outputs.jsonl`
Model outputs for all 250 multi-turn sessions across the four main systems (`B1`, `CoA-S`, `CoA-R`, `CoA-H`) and the `B1+reranker` ablation control (`data/b1_reranker_outputs.jsonl`, Section 4.4.4). Used to reproduce **Table 6** and the multi-turn ablation analysis.

## Pipeline Overview

The Chain-of-Agents (CoA) framework comprises four agents:

1. **Planner** — Identifies region-relevant lexical targets and policies from `prefer_map.yaml` and `rules.yml`
2. **Retriever** — Retrieves dialectal examples and usage patterns (`CoA-R` / `CoA-H` only)
3. **Generator** — Produces candidate utterances via LLM (GPT-4o, `n=6`, `temp=0.8`)
4. **Auditor** — Scores and re-ranks candidates using:

   `Score = 0.45 * DialectProb + 0.25 * LexiconHit - 0.20 * BannedHit - 0.15 * SoftBan + 0.10 * Quality`

Four main system variants (plus the `B1+rerank` ablation control) are evaluated:

| System | Components |
|--------|-----------|
| B1     | Single regional prompt (no pipeline) |
| B1+rerank | B1 (`n=6` candidates) + Auditor reranking (ablation control) |
| CoA-S  | Planner + Generator + Auditor |
| CoA-R  | Planner + Retriever + Generator + Auditor |
| CoA-H  | CoA-R + post-generation hard constraints |

## Usage

### Requirements

```bash
pip install openai pyyaml
```

### Single-utterance evaluation (Tables 3–4)

```bash
# Run CoA pipeline
python scripts/run_coa.py \
  --prefer_map data/prefer_map.yaml \
  --region MX \
  --prompt "Responde como un asistente amable."

# Aggregate evaluation outputs into CSV
python scripts/collect_to_eval_csv.py \
  --inputs out/b1_test.jsonl out/coa_s_test.jsonl \
           out/coa_r_test.jsonl out/coa_h_test.jsonl \
  --out reports/test_eval.csv
```

### Multi-turn evaluation & Table 6 reproduction

```bash
# 1. Generate multi-turn outputs
python evaluation/run_multiturn_eval.py \
  --sessions data/multiturn_sessions.jsonl \
  --rules data/rules.yml \
  --out out/multiturn_outputs.jsonl

# 2. (Optional) Run B1+reranker ablation control
python scripts/run_b1_reranker.py

# 3. Reproduce Table 6 (Session Target Share Mean)
python scripts/score_multiturn_consistency.py \
  --sessions data/multiturn_sessions.jsonl \
  --outputs data/multiturn_outputs.jsonl \
  --lexicon data/lexicon_combined_cleaned.json \
  --out_rows reports/table6_rows.csv \
  --out_groups reports/table6_groups.csv
```

## Citation

If you use this resource, please cite:

```bibtex
@article{hwang2026coa,
  title={Do LLMs Speak Your Spanish? A Chain-of-Agents Approach to Regional Variation in Spanish},
  author={Hwang, Kyungjin},
  journal={Language Resources and Evaluation},
  year={2026},
  publisher={Springer Nature}
}
```

## License

This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
