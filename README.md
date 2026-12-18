# The Curious Case of the Vision Projector

Code for our CS 6316 (Machine Learning, UVA) project. It asks **what happens to visual information when it passes
through the projector of a multimodal LLM, and where visual understanding breaks** on the way to an answer.

We follow GQA objects, attributes and relations through every projector stage of six frozen models from three
families and into the language model:

| Family | Models | Projector |
|---|---|---|
| Qwen2.5-VL (QVL-2.5) | 3B, 7B | 2x2 token concat -> LayerNorm -> Linear -> GELU -> Linear |
| InternVL3 (IVL3) | 2B, 8B | pixel shuffle -> LayerNorm -> Linear -> GELU -> Linear |
| Gemma 3 (GEM3) | 4B, 12B | 4x4 average pool -> RMSNorm -> Linear |

The pipeline measures decodability with capacity-matched probes, compares it against box-only and name-only
shortcut baselines, and measures geometry. Inside the LLM it uses the logit lens, answer-position probes, a vision
cut-off, region ablation and LEACE concept erasure. In short, the MLP projectors keep decodable content and already
point it at the right words, Gemma's pooling loses objects smaller than one token, and answers form late inside the
LLM.

**Authors:** Ritabrata Chakraborty, Dimas Parikesit, Aleksandr Khindanov (University of Virginia).

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── .env.example              HF_TOKEN for the gated Gemma checkpoints (copy to .env)
├── demo.ipynb                quick look at the outputs, runs on CPU in seconds from results/tables
├── results/tables/           result tables from the full six-model run (used by the demo)
└── src/
    ├── main.py               command-line entry point, runs the pipeline stage by stage
    ├── config.py             YAML loading, --set overrides, HF cache / token setup, seeding
    ├── configs/
    │   ├── default.yaml      all experiment settings (models, data sizes, probe and QA knobs)
    │   ├── smoke.yaml        tiny overrides for an end-to-end check
    │   └── paths.example.yaml  machine-specific paths (copy to paths.yaml, git-ignored)
    ├── data.py               GQA download, scene-graph tables, vocabularies, probe tasks, question sets, scoring
    ├── models.py             wrappers for the three families, capture hooks, Tracer for in-LLM interventions,
    │                         multi-GPU replicas
    ├── extract.py            feature extraction into resumable shards
    ├── probes.py             PCA-whitened / standardised linear probes, MLP and k-NN probes, metrics, LEACE
    ├── analysis.py           probing, geometry, per-concept deltas, baselines, logit lens, summary, examples
    ├── qa.py                 Experiment-0 audit, causal erasure, projector-change vs correctness
    ├── flow.py               information flow inside the LLM (emergence, cut-off, ablation, funnel, modality gap)
    └── plots.py              every figure, drawn from the CSV tables
├── report_scripts/
│   ├── mk_tables.py          builds the LaTeX table bodies of the report from results/tables
│   └── qual_figs.py          builds the qualitative failure figures (Figs. 4, 7, 9, 10 of the report)
└── notebooks/
    └── projector_analysis_v2_original.ipynb   the notebook the results were produced with (outputs stripped)
```

### Where each method lives

| Method in the report | File | Run with `--stage` |
|---|---|---|
| Feature extraction at every projector stage | `src/extract.py` | `extract` |
| PCA-512 whitened linear probe (main probe) | `src/probes.py` (`pca_whitener`, `linear_probe`) | `probe` |
| Standardised linear, MLP and k-NN probes | `src/probes.py` (`zscore_fit_apply`, `mlp_probe`, `knn_bal_acc`) | `probe` |
| Box-only and names-only shortcut baselines | `src/analysis.py` (`baselines`) | `probe` |
| Geometry and per-concept AUROC changes | `src/analysis.py` (`geometry`, `concept_deltas`) | `probe` |
| Logit lens on image tokens | `src/analysis.py` (`run_logit_lens`) | `lens` |
| Nearest-word matching, modality gap, answer emergence, vision cut-off, region ablation, failure funnel | `src/flow.py` | `flow` |
| LEACE erasure and its effect on QA | `src/probes.py` (`leace_fit`), `src/qa.py` (`run_causal`) | `causal` |
| Projector change vs. answer correctness | `src/qa.py` (`run_link`) | `link` |
| Direct / few-shot / CoT audit (Experiment 0) | `src/qa.py` (`audit_exp0`) | `audit` |

Example: `python src/main.py --stage probe lens` (see *Running the pipeline* for the config flags).

## Setup

```bash
# 1. Python 3.10+ with a CUDA build of PyTorch (https://pytorch.org), then
pip install -r requirements.txt

# 2. Hugging Face token (the Gemma 3 checkpoints need the licence accepted on the Hub)
cp .env.example .env              # then edit HF_TOKEN

# 3. Paths (cache, data and output folders)
cp src/configs/paths.example.yaml src/configs/paths.yaml   # then edit
```

`paths.yaml` holds the only machine-specific settings:

| Key | Meaning |
|---|---|
| `hf_cache` | Hugging Face cache for model weights and the GQA parquet files (roughly 80 GB of weights for all six models) |
| `data_dir` | where the GQA scene graphs are downloaded |
| `out_dir` | all outputs: `features/`, `tables/`, `figures/`, `qa/`, `flow/` |
| `exp0_dir` | Experiment-0 prediction CSVs (only for the `audit` and `link` stages, see below) |

Hook targets follow module names in `transformers==4.57.6`. Other versions may rename them, and the wrappers then
fail loudly with "hooks did not fire".

## Quick look without a GPU

Open `demo.ipynb`. It reads `results/tables/` and draws the main figures and tables with the same plotting code as
the pipeline. Set `RESULTS = Path('outputs/tables')` in the first cell to inspect your own run. The last cell loads
one model on one image (GPU, off by default).

To regenerate every figure from tables:

```bash
python src/main.py --stage figures summary
```

## Running the pipeline

```bash
# smoke test: 30 images, a few questions, all stages, all models (minutes per model)
python src/main.py --config src/configs/default.yaml src/configs/smoke.yaml --stage all

# full run (delete or move the smoke outputs first)
python src/main.py --stage all

# one stage, some models, or overridden settings
python src/main.py --stage extract --models Gemma-3-4B Gemma-3-12B
python src/main.py --stage probe --set probe.n_boot=100 probe.run_mlp=false
```

Every stage reads the previous stages' outputs from `out_dir` and skips work that is already done, so an
interrupted run can simply be restarted. Model stages use every visible GPU, with one model replica per GPU.
Restrict them with `CUDA_VISIBLE_DEVICES`.

| Stage | GPU | What it does | Main outputs (`out_dir/tables` unless noted) |
|---|---|---|---|
| `data` | no | downloads GQA scene graphs and images, selects 1,500 val images, builds object / relation tables and probe tasks (always runs first) | `objdf.pkl`, `reldf.pkl`, `vocab.json` |
| `audit` | no | rescoring of Experiment 0 (CoT parse audit, GQA semantic types, containment) | `exp0_*.csv` |
| `extract` | yes | per model: region-pooled features at every projector stage and two LLM layers, random token cells, token bank, logit-lens ranks | `features/<model>/shard_*.pt`, `meta.json` |
| `probe` | optional | linear (PCA-512 whitened and standardised), MLP and k-NN probes; position probes; geometry; per-concept AUROC deltas with bootstrap CIs; shortcut baselines; null check; size stratification; LDA | `probe_all`, `probe_baselines`, `concept_deltas`, `stage_transitions`, `geometry_all`, `null_check`, `object_size_stratified`, `table1_*`, `table3_*` |
| `lens` | no | logit-lens readability of names and attribute words on image tokens | `logit_lens` |
| `causal` | yes | LEACE and random erasers (colour, position) at the projector; no-vision condition; answers on test-dev sets and on held-out val questions | `qa/causal_v2_*.csv`, `qa/valqa_*.csv`, `causal_erasure`, `erasure_checks` |
| `link` | no | projector change of required concepts vs answer correctness (concept level and instance level) | `table4_*`, `qa_concept_logit`, `qa_instance_logit` |
| `flow` | yes | 14 prefill passes per question (clean, no vision, 10 cut-offs, target / random region ablation), then all flow analyses | `flow/*`, `answer_emergence*`, `vision_cutoff`, `transfer_depth`, `region_ablation`, `failure_funnel`, `answer_position_probe`, `modality_gap`, `vocab_alignment`, `gradual_output_examples` |
| `explain` | no | qualitative per-image summaries for the first three models | `figures/fig8_explain_*` |
| `figures` | no | every figure from the tables | `figures/*.png`, `*.pdf` |
| `summary` | no | one row per model | `summary` |

On one A100-80GB, extraction takes roughly 10 to 25 minutes per model for 1,500 images. The causal stage takes
longer: it answers 1,500 test-dev questions under eight conditions plus 1,500 val questions. The flow stage runs
14 prefill passes for each of its roughly 770 questions.

### Experiment 0 (prompting baseline)

The direct / two-shot / chain-of-thought GQA runs were made with a separate script that is **not part of this
repository**. The `audit` stage and the concept-level part of `link` read its outputs from `exp0_dir`. They expect
files named `*__*.csv` with at least the columns `model, question_id, image_id, prompt_mode (direct | fewshot | cot),
gold, prediction_raw, prediction_parsed, correct, response_words`. Without these files both steps are skipped and
everything else runs.

## How the measurements work

- **Token order.** All three families give 256 LLM image tokens for a 448x448 input. Qwen's merger runs in window
  order, so its rows are permuted with the vision tower's window index, and the permuted projector output must equal
  the LLM's layer-0 image inputs exactly, or the run stops with an error. InternVL and Gemma rows are matched to the
  LLM input by cosine. `meta.json` records `perm_ok` and an orientation check on a left-red / right-blue image. The
  shipped Qwen2.5-VL-3B meta says `perm_ok: false`. The current code cannot write that value for Qwen, so it most
  likely comes from an earlier version of the check run on the uniform grey test image. Its orientation check
  separates the two halves clearly (0.97 vs 0.32 at the projector output).
- **Probes.** Every stage is reduced to its top 512 principal components, fit on train objects, and whitened there
  (`pcaw`). Every stage is therefore probed with the same capacity. A full-width whitened probe instead tracks layer
  width; to reproduce that artefact, add `white` to `probe.protocols`. Splits are by image (test, then val for
  lambda selection, rest train). Balanced accuracy is the headline metric.
- **Shortcut baselines.** The same probes trained on box coordinates alone and on object names alone. Box geometry
  alone decodes left / right perfectly, and names alone explain most of the semantic-relation accuracy.
- **Interventions** replace image-token states with the mean image token instead of zeroing them, so activations stay
  in distribution. No vision fills every image token at the LLM input. The cut-off fills all image positions after
  layer l. Region ablation fills the queried object's cells, with an equal-size random region as control.
- **Answer scoring** inside the flow experiments uses the first token of the gold answer, in several casings.

## Caveats

- Probe accuracy measures linear (or MLP) **accessibility**, not information content.
- The "(n.s.)" mark in `summary.csv` uses a noise floor, not a significance test. The floor is the largest
  balanced-accuracy change at transitions that cannot change decodability (Qwen norm->lin1, Gemma norm->proj),
  over all probes and tasks. In our run it was 0.177, set by a small task (material, 140 test objects), so it is
  lenient. Per-concept deltas in `concept_deltas.csv` have paired-bootstrap 95% CIs and are the stricter test.
- LEACE removes only linearly decodable information. `erasure_checks.csv` shows how much an MLP still recovers, so
  erasure effects are lower bounds.
- Gemma 3 4B and 12B share the same encoder and pooler, so their vision and pool features are identical.
- All results come from GQA. Links between projector change and errors are correlational, except for the masking
  and erasure experiments.
