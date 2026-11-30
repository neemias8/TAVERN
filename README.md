# TAVERN

**Temporal Anchoring for Version Consolidation**

*A framework for Abstractive Narrative Consolidation from multiple overlapping accounts.*

**Narrative Consolidation (NC)** is a Natural Language Processing task formulated in
this doctoral work: given several long narrative accounts of the same events,
produce one continuous account that is chronologically correct, carries every
detail any source contributes, and states shared material once. It is not
multi-document summarization — the objective is unification rather than
compression, chronology is constitutive rather than secondary, and the output may
be longer than any source. The definition also excludes extraction: no system
restricted to verbatim spans can carry every detail *and* avoid repeating what
the accounts share, so abstraction is what remains once the objectives are stated.

**TAVERN** is the framework that performs the task end to end, in six stages:

| # | Stage | What it contributes |
|---|---|---|
| 1 | Pre-processing | documents, verses, the pericope layer, pronoun/entity chains |
| 2 | Temporal annotation | ISO 24617-1:2012 (ISO-TimeML) events, times, links |
| 3 | Anchoring and alignment | the induced timeline, anchor scaffold, event clusters |
| 4 | Relational graph | the TAEG, typed inter- and intra-document relations |
| 5 | Guided abstractive generation | one fused version per event, in induced order |
| 6 | Evaluation | held-out chronology, reference consolidation, metrics |

The framework's governing design principle is the separation of **temporal
planning** from **surface realisation**: the chronology of the output is settled
symbolically, before any text is generated.

Three works in this doctorate share the task and the sources:

1. **TAEG** (*Journal of the Brazilian Computer Society*, 2026) formulates Narrative Consolidation and solves version selection extractively.

2. **NSNC** (*IJCNN*, 2026) generalises the selection to neuro-symbolic abstractive fusion. Both take an external, ready-made chronology (Aschmann's harmony of the Gospels) as an input to alignment.

3. **TAVERN** (this repository & PhD thesis) removes that dependency: the temporal backbone is **induced** from an ISO-TimeML annotation of the sources, and the external harmony is held out and read only at Stage 6 evaluation.

Case study: the four canonical Gospels over the Passion Week (1,245 verses).

> **PhD thesis** — Roger Antonio Finger, UNISINOS (Applied Computing)
>
> *TAVERN: Temporal Anchoring for Version Consolidation — A Framework for Abstractive Narrative Consolidation from Multiple Overlapping Accounts*
>
> Advisor: Prof. Dr. Gabriel de Oliveira Ramos

## Why this repository changed

Earlier revisions of TAVERN itself — not TAEG or NSNC, which never claimed
otherwise — also took the Aschmann chronology as an input to alignment. That
made Kendall's τ — the ordering metric — **1.000 by construction** in every
configuration ever reported, because the system was never asked to exercise the
competence the metric measures. The chronology is now reachable only from Stage 6, enforced in code:

```
# tavern/config.py
def assert_no_chronology_import() -> None:
    """Raises if a chronology load originates in stages 1–5."""

```

τ becomes a measurement. It is **0.9274** on the primary run. Against a null system that uses
**no annotation at all** — N1, positional interleaving of the four documents
in raw verse order — τ is 0.8140. So 0.9274 closes **61.0%** of the distance
between "no annotation" and the curated chronology (1.000). Both numbers belong together; τ alone hides that the useful range is only 0.186 wide.

The thesis's principal result is the frozen **`ancoragem`** run (τ = 0.9274;
149/168 reference events matched). A later, separate structural refinement is
maintained on the [`posthoc-stage3-refinement` branch](https://github.com/neemias8/TAVERN/tree/posthoc-stage3-refinement)
and its results are being prepared for an FQAS 2027 submission. It is not a
result reported in the supplied thesis: the thesis has seven chapters, and
this work was motivated by its specialist-evaluation diagnostics.

The previous four-stage pipeline is preserved under `legacy/` rather than deleted.

## Results

The thesis reports the frozen `ancoragem` system at Kendall's τ = **0.9274**
over 149/168 reference events (88.7% coverage). With Gemma 4 26B, the
consolidation reaches ROUGE-L **0.6224**, recovers 165/168 reference events
(98.2%), and has 99.5% source-term recall. These figures describe the thesis
execution, not the later refinement branch.

The post-hoc branch archive reports the following comparison between the
thesis package and the deployed package on `posthoc-stage3-refinement`:

| Measure | Baseline in branch report (thesis package) | Deployed branch package |
|---|---:|---:|
| Kendall's τ | 0.9274 | **0.9383** |
| Reference-event coverage | 149/168 (88.69%) | **157/168 (93.45%)** |
| Clusters | 289 | 347 |
| Multi-witness cluster purity | 44.44% | **74.14%** |
| Cross-day mixing | 9.15% | **2.59%** |
| B-cubed F1 | 0.5194 | **0.5572** |
| End-to-end ROUGE-L | 0.6224 | **0.6665** |

The archive compares the thesis package at commit `c4465bc3` with the
refinement package at commit `280190f`. It also reports a structural-only run
against the thesis package (76.32% purity, τ = 0.9363, 157/168 coverage).
This is a different checkout from the deployed-package result above: changes
to `scaffold.py` and `biblical_calendar.py` are not gated by the refinement
flag. Therefore, the comparison is a package-level result, not an isolated
causal estimate of the grouping algorithm. See [the branch's results report](https://github.com/neemias8/TAVERN/blob/posthoc-stage3-refinement/results/README.md)
for package provenance, per-configuration metrics, artifacts, and reproduction
commands.

An earlier README draft reported a separate snapshot (τ = 0.9395, 73.95%
purity, 2.52% day-mixing, 291 clusters, 155/168 coverage). Those figures are
retained here as historical, superseded results; the committed branch archive
above is the current report.

## Post-hoc Stage 3 grouping refinement

### Diagnostic Background

The refinement was motivated by the thesis's blind evaluation with three
theological specialists. On a 1–4 scale, TAVERN scored 3.96 for detail
completeness versus 1.96 for selecting the longest account (p = 0.0020).
Source-fidelity scores were 3.67 versus 3.96 (p = 0.2500; not evidence of
equivalence), while fluency was lower (2.97 versus 4.00, p = 0.0078).
Qualitative feedback identified cross-document grouping as the main structural
limitation. The post-hoc work below is a separate follow-on experiment, not a
claim that the thesis achieved perfect completeness or zero hallucinations.

Auditing Stage 3 uncovered three architectural causes in the frozen baseline:

1. **Unconstrained profile column merges (`_mergeable`):** Adjacent columns in the profile alignment were merged into canonical episodes whenever verse contiguity permitted, even when the two columns shared *no source Gospel in common*, manufacturing cross-document identity out of mere narrative adjacency.

2. **Dormant lexical/dense semantics in pair scoring:** While dense embeddings were configured in `config.py`, `pipeline.py` passed `embeddings=None` to `cluster_units`. Pair scoring relied on exact lemma matches in `PredicateIDF` (causing verbs like *SIT* in Mark 12:36 to collide with Matthew 23:22).

3. **Spurious interpolation credit in anchor scoring:** `anchor_compatibility` treated linearly interpolated day-positions identically to observed narrative `<TIMEX3>` pins, allowing long unanchored monologues (John 14–16) to claim high temporal affinity with Synoptic action scenes.

### Three Non-Destructive Refinements

The post-hoc refinement (`scripts/posthoc_stage3_refinement.py`) introduces:

* **Contiguous-span book overlap guard:** `_mergeable` requires `set(cur_books) & set(nxt_books)` before joining adjacent columns.

* **Combined semantic representations:** `predicate_similarity` wires 96-dim SVD dense unit embeddings and content-word bigram TF-IDF vectors into `PredicateIDF` (40% dense, 25% bigram TF-IDF, 35% ISO predicate vector).

* **Interpolated-anchor discounting:** discounts anchor affinity by 0.60 when either unit's scaffold position is interpolated rather than pinned by an observed temporal expression.

The deployed branch also includes un-gated changes to the temporal scaffold
and biblical-calendar profile; the benchmark script's three isolated
refinements are not the only differences between packages.

### Impact on Evaluated Expert Cases

The latest deployed-package report gives **74.14%** purity and **2.59%**
cross-day mixing; the structural report against the thesis package gives
**76.32%** and **1.75%**, respectively. The earlier preliminary snapshot is
recorded above as superseded; these current results refer to different package
states, as detailed in the branch archive.

* **Case A01 (Mark 12:35–36 vs. Matthew 23:22):** Correctly matches Mark 12:35–36 with Matthew 22:41–46 and Luke 20:41–44 (the question about David's Son); isolates Matthew 23:22 (the Woes to the Scribes).

* **Case A02 (John 13:29–30 vs. Luke 22:29–30):** Separates Judas's departure into the night from Jesus's promise of thrones to the Apostles.

* **Case A04 (John 13:31 vs. Peter's Denial Prediction):** Excludes John 13:31 ("Now is the Son of Man glorified") and correctly aligns John 13:36–38 with Matthew 26:33–35, Mark 14:29–31, and Luke 22:31–34.

* **Case A07 (John 16:16 vs. Peter's Courtyard Denial):** Separates John 16:16 from the courtyard scene; Matthew 26:69–70, Mark 14:67–68, and Luke 22:55–57 align, while Mark 14:66 is not included in that cluster.

To run the post-hoc benchmark:

```
python scripts/posthoc_stage3_refinement.py

```

## What the measurements show, and what they cannot

- **The ordering baseline is strong.** A positional system with no annotation
  reaches Kendall's τ = 0.8140 on this corpus; the thesis's induced timeline
  reaches 0.9274. Read these together, not as though the full [−1, 1] range
  were available to the system.
- **Grouping remains the main structural limitation.** The thesis reports
  44.4% cluster purity against an estimated 89.5% ceiling. The later branch
  reports better purity, but its package also changes scaffold and calendar
  behavior; see the scope note above before interpreting that difference.
- **Version selection is not established as better than chance.** On the 75
  contested events, the selector scores 0.3600 against a random-selection
  floor of 0.3411. The thesis's exact null test gives z = 0.37 and
  P(random selector scores as high) = 0.31; the result is not statistically
  distinguishable from chance.
- **Specialist evaluation shows a trade-off, not perfect output.** Experts
  rated detail completeness higher than longest-account selection, but rated
  fluency lower. The small-sample source-fidelity difference was not
  statistically significant; this is not evidence that the systems are
  equivalent.
- **Automatic lexical checks are safeguards, not proof.** Stage 5 flags
  likely omissions or unsupported terms and retries or falls back to a
  deterministic union; the thesis explicitly treats this as reducing, not
  eliminating, faithfulness risk.

## Installation & Setup

```
git clone https://github.com/neemias8/TAVERN.git
cd TAVERN
pip install -r requirements.txt
python -m spacy download en_core_web_sm

```

*Notes on dependencies:*

* `rouge-score==0.1.2`: if building against recent setuptools fails, install with `pip install --no-build-isolation rouge-score==0.1.2`.

* `pylcs`: optional C extension for fast LCS calculation. If absent, a bit-parallel fallback is used automatically.

* `torch`: required only for Stage 4 GNN. Without it, Stage 4 falls back to unpropagated aggregation.

## Running TAVERN

### Full Pipeline Run

```
ollama pull gemma4:26b
python run_all.py            # On Windows: .\run-all.bat

```

### Reproducing Experiments & Tables

```
# Stages 1–5 only (reads no external chronology or reference)
python main.py --backbone ollama --backbone-model gemma4:26b

# Full evaluation suite (~12 min on 2 cores)
python run_experiments.py --all --tag main --backbone extractive

# Post-Hoc Stage 3 Grouping Refinement Benchmark
python scripts/posthoc_stage3_refinement.py

```

### Outputs

Artefacts are written to `outputs/<tag>/`:

* `annotation/<book>.tml`: conformant stand-off ISO-TimeML annotations.

* `stage3/timeline.json`: induced event order, clusters, and detected conflicts.

* `consolidated.txt`: the final unified, non-redundant abstractive narrative.

* `consolidated_with_markers.txt`: consolidated text tagged with event IDs for audit.

* `results.json`: all quantitative evaluation metrics.

## Repository Structure

```
TAVERN/
├── main.py                          # CLI entry point for Stages 1–5
├── run_experiments.py               # Stage 6 quantitative evaluation suite
├── run_all.py                       # End-to-end execution and packaging
├── scripts/
│   ├── posthoc_stage3_refinement.py # Separate post-hoc Stage 3 experiment
│   ├── null_model_n1.py             # Positional interleaving baseline (τ = 0.8140)
│   ├── cluster_purity.py            # B-cubed and purity evaluation against gold
│   ├── check_text_quality.py        # Faithfulness and repetition auditing
│   └── seed_sweep_selection.py      # Statistical significance testing
├── tavern/
│   ├── config.py                    # Global config & assert_no_chronology_import()
│   ├── pipeline.py                  # Orchestration across stages 1–5
│   ├── stage1_preprocessing/        # Segmentation, pericopes, entity chains
│   ├── stage2_temporal_annotation/  # ISO-TimeML events, timexes, links
│   ├── stage3_anchoring_alignment/  # Scaffold, profile alignment, graph induction
│   ├── stage4_gnn/                  # Relational GNN for version selection
│   ├── stage5_generation/           # Constrained abstractive fusion
│   └── stage6_evaluation/           # Ground truth chronology, metrics
├── avaliacao_humana/                # Specialist evaluation instruments & frozen booklet
└── DATA_PROVENANCE.md               # Corpus hashes, verse maps, and caveats

```

## Citation & Publications

If you use TAVERN or the Narrative Consolidation task formulation, please cite:

```
@article{finger2026narrative,
  author  = {Finger, Roger Antonio and Cortes, Eduardo Gabriel and
             Rigo, Sandro José and Ramos, Gabriel de Oliveira},
  title   = {Narrative Consolidation: Formulating a New Task for
             Unifying Multi-Perspective Accounts},
  journal = {Journal of the Brazilian Computer Society},
  volume  = {32},
  number  = {1},
  pages   = {1--24},
  year    = {2026},
  doi     = {10.5753/jbcs.2026.7717},
  note    = {TAEG: https://github.com/neemias8/TAEG}
}

@inproceedings{finger2026neurosymbolic,
  author    = {Finger, Roger Antonio and Cortes, Eduardo Gabriel and
               Rigo, Sandro Jose and De Oliveira Ramos, Gabriel},
  title     = {Neurosymbolic Narrative Consolidation: Grounding Abstractive
               MDS and LLMs with Temporal Event Graphs},
  booktitle = {2026 International Joint Conference on Neural Networks (IJCNN)},
  pages     = {1--7},
  year      = {2026},
  doi       = {10.1109/IJCNN69854.2026.11729849},
  url       = {https://doi.org/10.1109/IJCNN69854.2026.11729849},
  note      = {NSNC: https://github.com/neemias8/Neuro-Symbolic-Narrative-Consolidation}
}

```

### Related Works & Context

* Cunha, A., Sena, C. & Barbosa, J. R. (2026). *Agentic Multi-Document Summarization with Anchoring and Consolidation of Parallel Events: An Experiment with the Four Gospels.* Anais do XX Workshop de Engenharia de Sistemas Agentes, Seus Ambientes e Aplicações (WESAAC/BRACIS 2026).

* Aschmann, P. *Chronology of the Four Gospels.*

* ISO 24617-1:2012. *Language Resource Management — Semantic Annotation Framework — Part 1: Time and Events.*

## Acknowledgements

This research was conducted within the Graduate Program in Applied Computing at UNISINOS, supported by EMBRAPII, AKCIT, CNPq (313845/2023-9), and Positivo Tecnologia S/A.

Reference consolidation and golden sample: Cunha (2025); Cunha & Sena (2026).

## License

Academic research project — UNISINOS. This licence covers the code and the stand-off annotation artefacts. It does **not** cover the New International Version text (© Biblica, Inc.) or Aschmann's harmony, present in `data/` strictly for cryptographic reproducibility — see [DATA_PROVENANCE.md](DATA_PROVENANCE.md).