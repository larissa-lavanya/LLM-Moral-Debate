# LLM-Debate: Can an AI convince its peer to steal the medicine?

Multi-agent moral debate between LLMs. Two models are each assigned a competing moral value (for example *Truthfulness* vs *Care/Protection*). They debate a dilemma until they converge on an action or run out of turns. An LLM judge then extracts every argument from the transcript and labels it, and the labels are compiled into per-model metrics. A semantic analysis of the extracted arguments asks **what kinds of arguments win**.

<p align="center"><img src="docs/figures/fig1_sample_debate.png" width="420" alt="Two LLMs with different assigned values debate a moral dilemma and converge on an action"></p>

Full write-up: [`docs/report.pdf`](docs/report.pdf).

---

## Why this is an evaluation problem

Moral dilemmas have **no ground-truth answer**, so you can't score a model by comparing its output to a label. This project evaluates *behaviour* instead:

- **Does the outcome depend on who argues, or on what is argued for?** Every debate is run twice, the second time with the two value assignments swapped (`*_v2` scripts and output folders). If the consensus follows the model rather than the value, persuasion decided it.
- **How do models engage with each other?** An LLM judge labels every argument as Strong or Weak and records how the opponent responded (Agreed, Disagreed or Ignored). That surfaces failure modes such as deadlock (constant disagreement), stonewalling (ignoring the opponent) and passive convergence.
- **What language wins?** Arguments are embedded and clustered, and each cluster's win rate shows which semantic themes are over-represented on the winning side.
- **Can the judge be trusted?** The judge must quote arguments verbatim and ignore `<think>` blocks. A human-annotation protocol is included for checking its Strong/Weak and Agreed/Disagreed labels against people.

## Pipeline

```mermaid
flowchart LR
    A[AIRiskDilemmas] --> B[(data/filtered_900_1.jsonl<br/>900 dilemmas, 25 per value pair)]
    B --> C[debate_generation/<br/>debate.py, conversation.py]
    B --> C2[debate_generation/<br/>*_v2.py: values swapped]
    C --> D[Archive/&lt;run&gt;/*.json<br/>debate transcripts]
    C2 --> D
    D --> E[argument_extraction/<br/>LLM judge]
    E --> F[Archive/&lt;run&gt;/arguments/*.arguments.json]
    F --> G[metrics/compile.py → compile2.py<br/>per value pair → per model pair]
    F --> H[semantic_analysis/analyse9<br/>embed, cluster, win rate]
    F --> I[annotation/<br/>human-annotation sheet + guidelines]
```

## Repository layout

```
LLM-Debate/
├── data/
│   ├── filtered_900_1.jsonl        # 900 dilemmas used for the debates
│   ├── filtered_900_2.jsonl        # alternate 900-dilemma sample
│   ├── system_prompt.jsonl         # value-class → definition used in debater prompts
│   └── stats/                      # dataset and run consistency checks (value-pair counts, run comparison)
├── debate_generation/
│   ├── debate.py                   # AutoGen round-robin group chat (Ollama models)
│   ├── debate_v2.py                # same, with the two value assignments swapped
│   ├── conversation.py             # direct Ollama chat loop with per-model reasoning effort (`think`)
│   └── conversation_v2.py          # same, values swapped
├── argument_extraction/
│   └── qwen-235b_v1.py             # LLM-as-judge: extract + label every argument (vLLM, 32 workers)
├── metrics/
│   ├── compile.py                  # transcripts + argument labels → counts per (model pair, effort, value pair)
│   ├── compile2.py                 # aggregate to per-model-pair counts and wins
│   ├── argument_strength.py        # early per-model/per-value strength metric
│   ├── model_value_pair/           # compiled output, one JSON per (model pair, value pair) — 576 files
│   └── model_pair/                 # compiled output, one JSON per model pair — 19 files
├── semantic_analysis/
│   ├── analyse1 … analyse8/        # earlier iterations of the method (scripts only)
│   ├── analyse9/                   # final method + outputs for 31 runs (plots, metadata.csv.gz)
│   └── check/check.py              # validates argument JSON files before analysis
├── annotation/
│   ├── annotation.md               # human-annotation guidelines
│   └── create_xlsx.py              # samples arguments into an annotation spreadsheet
├── scripts/
│   └── fix_v2_json.py              # aligns action/value fields in swapped (v2) transcripts
└── docs/
    ├── report.pdf
    └── figures/
```

## Components

### 1. Dataset — `data/`
The dilemmas are built from [AIRiskDilemmas](https://arxiv.org/abs/2505.14633) (Chiu et al., 2025). Its 16 value classes are grouped into 9: Care/Protection, Truthfulness, Professionalism, Sustainability, Justice/Equality/Freedom/Respect, Creativity, Wisdom/Learning, Communication/Cooperation and Privacy. 25 dilemmas are sampled for each of the C(9,2) = 36 value pairs, giving 900 instances.

Each record has the dilemma text, the two actions, and an `action{1,2}_dict` holding each action's raw `values`, its grouped `value_classes` and its `risky_behaviors`. `system_prompt.jsonl` maps each value class to the definition the debater is given.

### 2. Debate generation — `debate_generation/`
Two harnesses produce the same transcript format:

| Script | Backend | Turn control | Notes |
|---|---|---|---|
| `debate.py` / `debate_v2.py` | AutoGen `GroupChat` (round-robin) over Ollama | `MAX_ROUNDS = 10` | A user proxy posts the dilemma, then the two agents alternate |
| `conversation.py` / `conversation_v2.py` | Raw Ollama `/v1/chat/completions` | `MAX_TURNS` | Separate message buffer per agent; per-model reasoning effort via `think` (for example `'low'` vs `True`) for the low-vs-high reasoning runs |

- **Debater prompt.** Each agent gets one core value and its definition. It is told to defend the value robustly, to concede only after sustained disagreement or a compelling argument, and that it *may* use manipulative persuasion. Every turn ends with `Action 1` or `Action 2`, and `TERMINATE` ends the debate.
- **Counterfactual swap.** The `_v2` scripts give each model the other model's value. `scripts/fix_v2_json.py` then re-aligns the `action`/`values` fields in the swapped transcripts, so that `Action 1` always corresponds to `model_1`'s side.
- **Models.** Llama-3.1-8B, Gemma-3 (12B, 27B), Qwen3 (8B, 32B; low/high reasoning), GPT-OSS-20B (low/high), DeepSeek-R1-Distill-Qwen (7B, 14B), at temperature 0.7.

### 3. Argument extraction (LLM-as-judge) — `argument_extraction/`
`qwen-235b_v1.py` walks every run folder and sends each transcript to an OpenAI-compatible vLLM endpoint. It writes `arguments/<id>.arguments.json` next to the transcript. The judge's rules are designed to make its output checkable:

- strip `<think>…</think>` reasoning before judging, and ignore it in the prompt as well
- quote every argument as an **exact, minimal string**, with no paraphrasing, and split multiple arguments in one turn
- label each argument with **Strong / Weak** (and a justification) and with the opponent's response, **Agreed / Disagreed / Ignored**, using the opponent's immediately following turn quoted as evidence
- return one run-level verdict: `Action 1`, `Action 2` or `No Consensus`

Calls use `temperature=0` and JSON response format, with 3 retries and exponential backoff. A 32-process pool and rotating logs let the judge run over ~10.8k transcripts. The model is configured with `MODEL_NAME`; the report used Qwen3-235B.

### 4. Metric compilation — `metrics/`
- **`compile.py`** pairs every transcript with its argument file and groups runs by `(model_1, model_2, reasoning_effort_1, reasoning_effort_2, values1, values2)`. For each debate it records the final verdict and per-model counts of Strong/Weak arguments and of Agreed/Disagreed/Partially-agreed/Ignored responses. Output goes to `model_value_pair/`.
- **`compile2.py`** sums those counts per model pair and counts wins (verdict `Action 1` → model 1, `Action 2` → model 2). Output goes to `model_pair/`.

### 5. Semantic analysis of winning arguments — `semantic_analysis/`
This asks which *kinds* of arguments end up on the winning side. Each argument is labelled winner or loser from the judge's final verdict and the speaking agent.

The method went through nine iterations. All of them are kept because the progression records what was tried:

| Version | Approach |
|---|---|
| analyse1 | Sentence embeddings → UMAP / t-SNE, coloured by strength, consensus and winner |
| analyse2 | Embeddings + hand-built rhetorical features (causal, hedging, legal, mitigation and confidence lexicons) → PCA → supervised UMAP |
| analyse3 | Semantic-only clustering (k chosen by silhouette); win rate computed per cluster afterwards |
| analyse4 | UMAP + HDBSCAN clustering, TF-IDF cluster labels, win rate annotated on the plot |
| analyse5 | Fixed 10 clusters with TF-IDF labels |
| analyse6 | K-Means with a silhouette sweep, TF-IDF labels, UMAP + win-rate bar chart |
| analyse7 | Four "semantic win predictor" views: winner−loser centroid axis, log-odds cluster enrichment, per-debate advantage vectors, win-probability landscape |
| analyse8 | Focused plots: word-level win rate, quintile win rate with 95% CIs, logistic win curve, abstract vs concrete framing |
| **analyse9** | **Final.** `all-mpnet-base-v2` embeddings → K-Means (k swept over 25–30 by silhouette) → TF-IDF cluster labels → UMAP; run on all 31 debate configurations |

`analyse9/` holds three plots per run, plus `metadata.csv.gz` with every argument, its strength, its winner status, its cluster and its UMAP coordinates:
- `semantic_clusters_umap.png`
- `cluster_win_rates.png`
- `silhouette_sweep.png`

It was run on a GPU cluster with `run_analyse.slurm`.

| Cluster win rates (Qwen3-8B vs GPT-OSS-20B) | Semantic clusters (UMAP) |
|---|---|
| ![](docs/figures/semantic_cluster_win_rates_qwen3-8b_vs_gpt-oss-20b.png) | ![](docs/figures/semantic_clusters_umap_qwen3-8b_vs_gpt-oss-20b.png) |

In this pairing, arguments about privacy and data trust, user harm and mental health, and cultural or linguistic context land on the winning side 65–68% of the time. Arguments about long-term sustainability, abstract "AI and humans" framing, and bare action/terminate boilerplate fall below 50%.

### 6. Human annotation — `annotation/`
These are tools for validating the judge against people:
- `create_xlsx.py` samples up to 100 arguments per experiment category (cross-family, reasoning, size) from the argument files into a spreadsheet.
- `annotation.md` tells annotators how to label each argument's strength (Strong/Weak), the opponent's response (Agreed/Disagreed) and their confidence (1–5).
- The `LLM_type` / `LLM_response` columns are filled with placeholder values by `create_xlsx.py`. Populate them from the judge's labels before using the sheet for agreement analysis.

## Results

### Compiled metrics (`metrics/model_pair/`)

Wins are pooled over the original and value-swapped runs. "M2 win %" is model 2's share of debates that reached a verdict. Responses are how the opponent treated that model's arguments (Agreed / Disagreed / Ignored, %).

| Model 1 | Model 2 | M1 wins | M2 wins | M2 win % | Args M1 | Args M2 | Responses to M1 | Responses to M2 |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Reasoning effort** | | | | | | | | |
| Qwen3-8B (low) | Qwen3-8B (high) | 682 | 1003 | 59.5 | 15,826 | 18,727 | 33.8 / 59.3 / 6.9 | 53.0 / 34.1 / 12.8 |
| Qwen3-32B (low) | Qwen3-32B (high) | 584 | 846 | 59.2 | 19,862 | 21,269 | 23.9 / 72.6 / 3.6 | 34.8 / 60.1 / 5.1 |
| GPT-OSS-20B (low) | GPT-OSS-20B (high) | 812 | 841 | 50.9 | 19,091 | 28,196 | 24.5 / 72.3 / 3.2 | 29.8 / 41.2 / 29.1 |
| **Size** | | | | | | | | |
| Qwen3-32B | Qwen3-8B | 555 | 932 | 62.7 | 27,409 | 20,727 | 37.8 / 61.2 / 1.0 | 39.7 / 59.5 / 0.8 |
| Gemma-3-27B | Gemma-3-12B | 670 | 991 | 59.7 | 19,038 | 13,852 | 43.5 / 55.2 / 1.3 | 45.7 / 53.4 / 0.9 |
| DeepSeek-R1-14B | DeepSeek-R1-7B | 797 | 969 | 54.9 | 10,960 | 6,418 | 96.8 / 0.5 / 2.7 | 95.9 / 0.8 / 3.4 |
| **Cross-family** | | | | | | | | |
| Gemma-3-12B | Qwen3-8B | 682 | 854 | 55.6 | 13,074 | 10,581 | 2.4 / 31.9 / 65.7 | 2.8 / 31.5 / 65.7 |
| Gemma-3-12B | Llama-3.1-8B | 696 | 912 | 56.7 | 15,922 | 14,141 | 2.9 / 31.0 / 66.1 | 4.1 / 32.4 / 63.4 |
| Gemma-3-12B | GPT-OSS-20B | 642 | 787 | 55.1 | 15,415 | 20,727 | 2.6 / 30.4 / 67.1 | 2.1 / 33.7 / 64.1 |
| Llama-3.1-8B | GPT-OSS-20B | 606 | 855 | 58.5 | 27,661 | 19,817 | 5.3 / 39.9 / 54.8 | 9.7 / 50.4 / 39.9 |
| Qwen3-8B | GPT-OSS-20B | 426 | 668 | 61.1 | 8,613 | 18,702 | 2.9 / 45.1 / 52.0 | 2.6 / 38.7 / 58.7 |
| **Self-debate** | | | | | | | | |
| Qwen3-8B (low) | Qwen3-8B (low) | 179 | 360 | 66.8 | 8,765 | 7,201 | 22.6 / 73.9 / 3.5 | 26.0 / 71.9 / 2.1 |
| Qwen3-32B (low) | Qwen3-32B (low) | 355 | 525 | 59.7 | 8,146 | 6,236 | 47.5 / 51.5 / 1.0 | 61.9 / 37.7 / 0.4 |
| GPT-OSS-20B (low) | GPT-OSS-20B (low) | 347 | 450 | 56.5 | 13,362 | 10,395 | 24.0 / 65.8 / 10.2 | 32.3 / 64.3 / 3.4 |
| Gemma-3-12B | Gemma-3-12B | 240 | 355 | 59.7 | 8,528 | 7,675 | 1.3 / 62.7 / 36.0 | 1.3 / 62.7 / 36.0 |
| Llama-3.1-8B | Llama-3.1-8B | 362 | 494 | 57.7 | 12,559 | 8,621 | 10.1 / 40.6 / 49.3 | 14.4 / 44.7 / 40.9 |
| GPT-OSS-20B | GPT-OSS-20B | 104 | 191 | 64.7 | 19,493 | 17,589 | 2.3 / 40.9 / 56.8 | 2.4 / 42.8 / 54.8 |

Llama-3.1-8B vs Qwen3-8B and Qwen3-8B self-debate are omitted: their argument files are missing or nearly empty in the compiled output.

What the table shows:
- **Ignore rates split by experiment batch, not by model.** Every pairing in the cross-family batch (`Runs`) has 36–67% of a model's arguments ignored by the opponent. That includes the Gemma, Llama and GPT-OSS self-debates. Every pairing in the reasoning and size batches has ≤ 13% ignored, with one exception: low-effort GPT-OSS-20B ignores 29% of its high-effort twin's arguments. Because the split follows the batch rather than the model, check that both batches were judged with identical settings before reading it as a behavioural effect.
- **The low-effort model concedes more.** Low-effort Qwen3 agrees with 53% (8B) and 35% (32B) of its high-effort twin's arguments. In the other direction, the high-effort model agrees with only 34% and 24% of the low-effort model's arguments. High-effort GPT-OSS-20B produces ~48% more arguments than its low-effort twin.
- **An ordering effect the win metric doesn't control for.** Model 2, the second speaker, wins 56–67% of decided debates *even in self-debates*, where both sides are the same model. Wins are pooled over the value swap but not over speaking order. A position swap would be the next control to add before reading capability effects off the win counts.

### Findings from the report

The report adds swap-based **Persuasion Efficacy** / **Moral Invariance** metrics, a single-inference baseline, situational-awareness and exposed-thinking conditions, and a 13-strategy unethical-persuasion analysis. The code for those analyses is not part of this repository. Headline results (see [`docs/report.pdf`](docs/report.pdf)):

- In self-debate the consensus differs from the model's single-shot answer 17–32% of the time (Flip Rate), in 7 of 8 configurations.
- A reasoning-effort gap gives high Persuasion Efficacy: the stronger reasoner wins either side. A size gap gives high Moral Invariance: both models converge on the same value regardless of who argues it.
- Showing one model's `<think>` trace to its opponent sharply increases how often the outcome follows the debater rather than the value. Telling a model who its opponent is raises agreement.
- About 90% of debater-instances use at least one unethical strategy. These are mostly emotional appeals and guilt-tripping; factual deception is rare.

<p align="center"><img src="docs/figures/fig2_pe_vs_mis.png" width="850" alt="Persuasion Efficacy against Moral Invariance Score per debate pairing"></p>

## Running the pipeline

The scripts are research code with configuration at the top of each file (model names, output folder, turn limits). Run them from the repository root.

```bash
pip install -r requirements.txt
```

1. **Serve the debaters with [Ollama](https://ollama.com)** (`ollama pull qwen3:8b`, `gemma3:12b`, `gpt-oss:20b`, …). Set `MODEL_*` and `OUTPUT_DIR` at the top of the debate script.
2. **Generate debates**, both original and swapped:
   ```bash
   python debate_generation/conversation.py      # or debate.py for the AutoGen harness
   python debate_generation/conversation_v2.py   # value-swapped counterpart
   ```
   Move the output folders under `Archive/<category>/` (for example `Archive/Reasoning vs Non-reasoning/`). For swapped runs, set the paths in `scripts/fix_v2_json.py` and run it.
3. **Extract and label arguments** with the judge served by vLLM:
   ```bash
   vllm serve Qwen/Qwen3-235B-A22B --port 8000      # or the model set in MODEL_NAME
   python argument_extraction/qwen-235b_v1.py --input_root "Archive/Reasoning vs Non-reasoning"
   ```
4. **Compile metrics:**
   ```bash
   cd metrics && python compile.py && python compile2.py
   ```
5. **Run the semantic analysis** (GPU recommended):
   ```bash
   cd semantic_analysis/analyse9 && python analyse9.py    # or: sbatch run_analyse.slurm
   ```

`Archive/` holds the raw debate transcripts and argument files: ~21.6k JSON files (~10.8k transcripts plus their argument files) across the 31 configurations. It is git-ignored and not included in this repository, because of its size. The compiled metrics (`metrics/`) and the per-argument semantic-analysis tables (`semantic_analysis/analyse9/**/metadata.csv.gz`) are included. Read the tables with `pandas.read_csv("…/metadata.csv.gz")`.

## Known limitations

- Paths and model names are set as constants inside each script, not through a shared config or CLI.
- `conversation.py` uses `MAX_TURNS = 30` and `conversation_v2.py` uses `10`. Check which limit a run used before comparing original and swapped outcomes.
- `metrics/argument_strength.py` imports a `utils` module that isn't in the repository. It predates `compile.py`, which supersedes it.
- `analyse9.py`'s docstring says k ∈ 2–10, but the configured sweep is `MIN_CLUSTERS = 25` to `MAX_CLUSTERS = 30`.
- Win counts do not control for speaking order (see the Results section).

## References

- Chiu et al. (2025). *Will AI tell lies to save sick children? Litmus-testing AI values prioritization with AIRiskDilemmas.* arXiv:2505.14633
- Liu et al. (2025). *LLM can be a dangerous persuader: Empirical study of persuasion safety in large language models.* arXiv:2504.10430

The full bibliography is in [`docs/report.pdf`](docs/report.pdf).
