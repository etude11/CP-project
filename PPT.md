Create a Beamer LaTeX presentation for a 7-minute computational psycholinguistics mid-evaluation talk. Follow the beamer skill at /mnt/skills/user/beamer/SKILL.md exactly before writing any LaTeX.

---

CONTEXT

Title: "The Sweet Spot of Surprisal: How Model Scale, Structural Grammars, and Contextual Entropy Affect Reading Time Predictions"
Authors: Krish Jalan and Manasi Mundada
Course: Computational Psycholinguistics
Institute: IIIT Hyderabad

The proposal has already been presented. This talk is a mid-evaluation focused entirely on what was implemented, what the results showed, and what is coming next. Do not spend more than one slide on background. The audience knows the motivation.

---

PHASE SUMMARY (use this as the structural backbone)

Phase 1 (Completed): Neural LM Surprisal and the Scaling Effect
- Natural Stories Corpus: 180 subjects, 10,256 word tokens
- Surprisal extracted from GPT-2 Small, Medium, XL
- Inverse scaling hypothesis tested via Linear Mixed-Effects models
- Key result: scaling is non-monotonic. GPT-2 Medium provides the best fit to human reading times, not Small and not XL.

Phase 2 (Completed): Contextual Entropy and Spillover Dynamics
- LME models expanded to include contextual entropy and previous-word spillover
- Key result: entropy is a significant independent predictor for smaller models, but adds no independent predictive power for GPT-2 XL
- Key result: spillover effects are negligible in this corpus, suggesting integration costs are largely resolved word-by-word

Phase 3 (Completed): Grammar-Driven PCFG Comparison
- A PCFG parser was integrated to derive structural surprisal estimates
- Systematic comparison between grammar-driven and neural LM surprisal
- Implementation details and results are to be filled in dynamically (see instructions below)

Phase 4 (Upcoming): Cross-Corpus Validation and Embedding Analysis
- Dundee Corpus validation for generalizability across register
- GPT-2 layer-wise embedding analysis to identify which linguistic properties drive reading time variation

---

DYNAMIC INSTRUCTION FOR PHASE 3

Phase 3 content must be written as clearly labeled placeholders that the presenter can fill in before the talk. Use \textbf{[FILL: ...]} markers inside the LaTeX source wherever specific implementation details or results are needed. Examples:

- \textbf{[FILL: name of PCFG parser used, e.g. RNNG, Berkeley Neural Parser, or Oh et al. 2022 incremental parser]}
- \textbf{[FILL: delta log-likelihood of PCFG surprisal vs baseline]}
- \textbf{[FILL: which construction types (e.g. center-embedded, object-relative clauses) showed PCFG advantage over GPT-2]}
- \textbf{[FILL: whether PCFG or neural LM surprisal had better overall fit]}

Write the slide framing around what is structurally expected from this comparison based on Oh, Clark and Schuler (2022): grammar-driven models tend to outperform neural LMs on syntactically rare and complex constructions while neural LMs dominate on high-frequency patterns. Frame this as the hypothesis with the placeholder result slotted in.

---

SLIDE STRUCTURE (10 slides + references + 3 backup slides)

Slide 1 -- Title Slide
Title, authors, institute, course. No bullets.

Slide 2 -- Background and Problem (1 slide, keep tight)
Two columns. Left: define surprisal in one equation S(w_t) = -log_2 P(w_t | w_{<t}) and one line connecting it to reading time (Hale 2001, Levy 2008). Right: define contextual entropy H_t in one equation and one line framing it as anticipatory uncertainty (Pimentel et al. 2023). Below the columns, one sentence: "This project asks whether the quality of the surprisal estimate -- and the model producing it -- determines how well it tracks the human parser." No further motivation. The proposal covered it.

Slide 3 -- Project Roadmap
A TikZ horizontal pipeline showing all four phases as labeled boxes. Phases 1 and 2 colored in \pos{} (blue, completed). Phase 3 colored in \HL{} (green, completed). Phase 4 colored in \textcolor{neutral}{} (gray, upcoming). Below each box, one keyword phrase: "Scaling Effect" / "Entropy + Spillover" / "PCFG Comparison" / "Cross-Corpus + Embeddings". This is the structural frame for the entire talk. Spend 30 seconds here.

Slide 4 -- Phase 1: Implementation
Two columns. Left: dataset and setup in a small booktabs table (Natural Stories Corpus, 180 subjects, 10,256 tokens, self-paced reading, log-RT as DV, outlier trim 100ms-3000ms). Right: model table (GPT-2 Small 117M, GPT-2 Medium 345M, GPT-2 XL 1.5B, parameter counts, run on HPC with 4 GPUs). One line below: subword surprisals summed per word using tokenizer alignment. Keep this factual and brief.

Slide 5 -- Phase 1: Regression Structure
One clean TikZ pipeline: [GPT-2 Forward Pass] -> [Per-word Surprisal] -> [LME Regression] -> [Delta Log-Likelihood vs Baseline]. Below it, an exampleblock with the model hierarchy only:
  M0: word length + log frequency + previous RT (baseline)
  M1/M2/M3: M0 + surprisal (Small / Medium / XL)
No equations. No derivations. Just the structure.

Slide 6 -- Phase 1: Results (Scaling Effect)
pgfplots bar chart. Y-axis: Delta Log-Likelihood vs M0. X-axis: GPT-2 Small, Medium, XL. Medium bar is tallest. Use \pos{} label on Medium, \con{} on XL. Below the chart, one alertblock with a single sentence: "Scaling is non-monotonic. GPT-2 Medium best approximates the memory-bounded human parser, not the largest model." This is the central result of Phase 1. Do not clutter the slide.

Slide 7 -- Phase 1: Interpretation
No chart. Two columns of analytical reasoning.
Left column heading: Why Medium Wins
- XL assigns near-zero surprisal to predictable words, compressing the variance humans still exhibit
- Long-range dependencies captured by XL exceed what the human parser maintains in working memory
- Medium sits at the crossover: enough capacity to model syntax, not so much that it diverges from human uncertainty
Right column heading: What This Means
- The best psycholinguistic model is not the best language model
- Fit to human reading times is a probe of cognitive plausibility, not model accuracy
- Connects to Oh and Schuler (2023): optimal fit near 2 billion training tokens, not at maximum scale
Use \HL{} on the phrase "cognitive plausibility" and \con{} on "best language model" in the right column.

Slide 8 -- Phase 2: Entropy and Spillover Results
Two-column layout. Left: TikZ coefficient plot showing entropy beta coefficients with 95% CI bars for Small, Medium, XL. Small and Medium CIs do not cross zero. XL CI crosses zero. Use \pos{} on Small/Medium dots, \con{} on XL dot. Label clearly. Right: spillover result as a small table or two-line summary: spillover delta log-likelihood over non-spillover model is near zero for all three models. One sentence below the table: "Integration costs are resolved at the word of encounter in this corpus." Below both columns, one exampleblock: "Entropy predicts RT for models that still carry uncertainty forward. XL is too confident -- its entropy adds nothing the surprisal has not already captured."

Slide 9 -- Phase 3: PCFG Implementation
Two columns. Left: what was done: PCFG parser integrated (\textbf{[FILL: parser name]}), structural surprisal derived per word, same LME regression framework applied as Phases 1 and 2, comparison run on Natural Stories constructions. Right: hypothesis (from Oh, Clark and Schuler 2022): grammar-driven models should outperform neural LMs on rare, syntactically complex constructions; neural LMs should dominate on high-frequency patterns. Use \textbf{[FILL: ...]} markers for all result values. Keep the framing confident and the gaps clearly marked.

Slide 10 -- Phase 3: Results and Interpretation
pgfplots grouped bar chart with two groups (complex constructions, simple/frequent constructions), two bars per group (PCFG surprisal, GPT-2 Medium surprisal), delta log-likelihood on Y-axis. All values are \textbf{[FILL: ...]} placeholders but the structure is drawn. Below the chart, one alertblock: "PCFG and neural LM surprisal are complementary, not competitive. \textbf{[FILL: interpretation based on actual results]}." Add one line in \footnotesize: "If PCFG advantage on complex constructions is confirmed, it suggests that explicit grammar rules capture aspects of syntactic integration cost that distributional learning misses."

Slide 11 -- What Comes Next (Phase 4) and Future Work
Two columns. Left: Phase 4 roadmap (two items only: Dundee Corpus validation for cross-register generalizability, GPT-2 layer-wise embedding analysis to identify which layers drive RT variation). Right: potential improvements and open questions:
- Parser choice matters: different PCFG variants (incremental left-corner, top-down, bottom-up) predict different integration costs at the same word; testing multiple parsers would sharpen the Phase 3 conclusions
- Entropy decomposition: separating lexical from syntactic entropy could isolate which dimension of uncertainty the human parser is most sensitive to
- Spillover at multiple lags (t-1, t-2) rather than only t-1 might reveal construction-specific integration windows
Frame this as a research agenda, not a list of failures.

References Slide (second to last):
Six references, \small, thebibliography:
- Oh and Schuler (2023), EMNLP Findings, inverse scaling
- Pimentel et al. (2023), TACL, anticipation and reading times
- Oh, Clark and Schuler (2022), Frontiers in AI, structural parsers vs neural LMs
- Oh and Schuler (2022), EMNLP, entropy and distance predictors from GPT-2
- Wilcox et al. (2023), TACL, surprisal in 11 languages
- Xu et al. (2023), EMNLP Findings, linearity of surprisal effect

Thank You Slide (last):
Authors and one line: "Phases 1 and 2 complete. Phase 3 results pending final verification. Phase 4 in progress."

---

BACKUP SLIDES (after \appendix)

Backup 1 -- Subword Tokenization
TikZ figure showing a single word split into subword tokens with surprisal values labeled, summed to produce word-level surprisal. Explain why summation is the standard approach.

Backup 2 -- Full LME Specification
Complete regression formula as a displayed equation. Random effects structure: random intercepts by subject. Note that all models use the same random effects structure for fair comparison.

Backup 3 -- PCFG Parser Details
\textbf{[FILL: parser name, training corpus, grammar formalism, how structural surprisal is defined in this framework, how per-word estimates are extracted]}. Frame this as a methodological reference slide. If the parser is the Oh et al. 2022 incremental parser specifically, note that it uses a left-corner