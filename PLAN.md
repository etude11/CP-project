### Phase 3.1 — PCFG Setup and Surprisal Extraction (Local / HPC Option, ~2-4 hours)
**Script:** `06_extract_pcfg_surprisal.py`

* [cite_start]Initialize the Probabilistic Context-Free Grammar (PCFG) parser, adhering to the training and implementation configurations described in Oh, Clark & Schuler (2022)[cite: 20].
* Read `stories_words.csv` from `data/processed/`.
* Process the text incrementally. [cite_start]Because parsing explicit grammar rules to generate structural surprisal estimates can be CPU-intensive[cite: 17, 19], run this script locally first. If memory or runtime becomes a bottleneck, deploy it to HPC (using a simple CPU-heavy Slurm script: `run_pcfg.slurm`).
* Extract the per-word structural surprisal estimates for each token.
* Save to `outputs/surprisal/pcfg_surprisal.csv` with columns: `story_id | word_position | word | pcfg_surprisal`.

### Phase 3.2 — Merging PCFG Data & Annotation (Local, ~10 min)
**Script:** `07_merge_pcfg_outputs.py`

* Load the existing `outputs/merged/full_dataset.csv` (which contains your GPT-2 metrics, RTs, and controls).
* Load `outputs/surprisal/pcfg_surprisal.csv`.
* Left-join the new structural surprisal data on `story_id` and `word_position`.
* Create a new categorical column `construction_type`. [cite_start]Using the Natural Stories Corpus documentation, flag words belonging to syntactically complex and rare constructions (e.g., relative clauses) versus data-frequent linguistic patterns[cite: 11, 30].
* Save the updated file as `outputs/merged/full_dataset_with_pcfg.csv`.

### Phase 3.3 — LME Analysis for Grammar vs. Context (Local, ~20 min)
**Script:** `08_pcfg_lme_analysis.py`

* [cite_start]Fit Linear Mixed-Effects (LME) models to predict human reading times using the new PCFG metrics[cite: 23]. Group by subject ID.
* **Model Formulas to Add:**
    * `M8`: `log_rt ~ M0_controls + pcfg_surprisal` (Evaluates the baseline fit of the grammar-driven approach).
    * [cite_start]`M9`: `log_rt ~ M0_controls + pcfg_surprisal + surprisal_medium` (Joint model to test if the "white-box" PCFG structural rules explain variance above and beyond the opaque Transformer representations)[cite: 19].
* [cite_start]Compare the $\Delta$LogLik of the PCFG model (`M8`) against the neural LMs (`M1`, `M2`, `M3`) to conduct your systematic comparison[cite: 18, 26].
* [cite_start]**Sub-group Analysis:** Run the LME fits separately on the subsets defined by `construction_type` to test the hypothesis that PCFG outperforms LLMs on complex syntax while GPT-2 retains an advantage on common patterns[cite: 11].
* Append all new coefficients, p-values, and $\Delta$LogLik results to `outputs/lme/model_results.csv`.

### Phase 3.4 — Plotting PCFG Comparisons (Local, ~20 min)
**Script:** `09_pcfg_plots.py`

* **Plot 6 — Structural vs. Neural Surprisal ($\Delta$LogLik):** A bar chart comparing the baseline fit ($\Delta$LogLik versus `M0`) of the PCFG model against the GPT-2 models. [cite_start]This directly addresses the first half of RQ3[cite: 6]. 
* **Plot 7 — Construction-Dependent Advantage:** A grouped bar chart displaying the $\Delta$LogLik of PCFG versus GPT-2 Medium, split by the `construction_type` categories (Complex/Rare vs. Common). [cite_start]This visualizes the complementary, rather than competitive, nature of the two model families[cite: 12].