# [cite_start]Computational Psycholinguistics Project Proposal [cite: 1]

[cite_start]The "Sweet Spot" of Surprisal: How Model Scale, Structural Grammars, and Contextual Entropy Affect Reading Time Predictions [cite: 2]
[cite_start]Krish Jalan (2023101074) & Manasi Mundada (2023101087) [cite: 2]

## [cite_start]Research Questions [cite: 3]

* [cite_start]**The Scaling Effect:** How does the scale and training volume of a Transformer-based language model (e.g., GPT-2 Small vs. massive modern LLMs) impact the predictive power of its surprisal estimates on human reading times? [cite: 4]
* [cite_start]**Contextual Entropy:** Does incorporating contextual entropy (the expected surprisal of upcoming words) alongside traditional word surprisal improve the model's fit to human eye-tracking reading times during naturalistic reading? [cite: 5]
* [cite_start]**Grammar vs. Context (PCFG Comparison):** How do surprisal estimates derived from a Probabilistic Context-Free Grammar (PCFG) parser compare to those from Transformer-based LLMs in predicting human reading times, and on which classes of linguistic constructions does each model type hold an advantage? [cite: 6]

## [cite_start]Predictions (Hypotheses) [cite: 7]

[cite_start]Based on recent psycholinguistic benchmarking, we hypothesize an inverse scaling trend: smaller language models (such as GPT-2 Small) will exhibit a better linear fit to human reading times than massively over-trained models. [cite: 8] [cite_start]Highly parameterized LLMs may become "too perfect" at prediction and fail to accurately mirror the memory constraints and lossy context representations of the human parser. [cite: 9] 

[cite_start]Additionally, we predict that adding contextual entropy to our regression models will explain variance in reading times beyond simple surprisal, reflecting the fact that human readers engage in anticipatory processing based on uncertainty in upcoming context. [cite: 10] 

[cite_start]We further hypothesize a construction-dependent advantage: PCFG-derived surprisal estimates, which are grounded in explicit grammar rules, will outperform LLM surprisal on syntactically complex and rare constructions (particularly those in the Natural Stories Corpus), while GPT-2 models will retain an advantage on more common, data-frequent linguistic patterns. [cite: 11] [cite_start]This provides a complementary, rather than competitive, view of the two model families. [cite: 12]

## [cite_start]Methodology [cite: 13]

[cite_start]We will extract per-word surprisal, defined as [cite: 14] 
[cite_start]$S(w_{t})=-log_{2}P(w_{t}|w_{<t}),$ [cite: 15] 
and contextual entropy values from several models of varying sizes (e.g., GPT-2 Small, GPT-2 XL, and a larger open-weights model such as LLaMA) using the Hugging Face Transformers library. [cite: 16]

**PCFG Integration (Systematic Comparison):** In addition to neural LMs, we will incorporate a PCFG-based parser to derive per-word structural surprisal estimates. [cite: 17] Crucially, this is framed as a systematic comparison between grammar-driven and data-driven approaches not merely an auxiliary feature. [cite: 18] The PCFG model allows us to inspect the specific grammar rules firing at each word, providing an interpretable, "white-box" complement to the opaque representations of Transformer-based models. [cite: 19] We will follow training and implementation details described in Oh, Clark & Schuler (2022). [cite: 20]

1 [cite: 21]

**Embedding Space Analysis:** To better understand features captured by GPT-2, we will analyse its internal embedding space, examining which linguistic properties are encoded at different layers and how these relate to human reading time variation. [cite: 22]

To evaluate predictive power, we will fit Linear Mixed-Effects (LME) models to predict human reading times. [cite: 23] The baseline model will control for standard psycholinguistic variables, including word length, unigram/bigram frequency, and the reading time of the previous word. [cite: 24] Model-derived surprisal and entropy metrics from both neural and PCFG models will then be added incrementally. [cite: 25] By comparing model log-likelihoods (ALogLik), we can determine which architecture and metric combination best aligns with human cognitive effort. [cite: 26] Statistical analysis will be performed using 1me4 in R or statsmodels in Python. [cite: 27]

## Datasets [cite: 28]

* **The Dundee Corpus:** A widely used eye-tracking corpus containing reading data from native English speakers reading naturalistic newspaper text. [cite: 29]
* **The Natural Stories Corpus:** A dataset of self-paced reading and eye-tracking data designed with rare and syntactically complex constructions, allowing us to stress-test surprisal predictions on difficult linguistic phenomena. [cite: 30] This corpus is particularly central to our PCFG comparison, as the diversity of syntactic structures provides an ideal testbed for evaluating the advantage of grammar-driven surprisal over purely data-driven approaches. [cite: 31]

## Key References [cite: 32]

* Oh, B.-D., & Schuler, W. (2023). Transformer-Based Language Model Surprisal Predicts Human Reading Times Best with About Two Billion Training Tokens. [cite: 33] Findings ACL: EMNLP 2023, pp. 1915-1921. https://aclanthology.org/2023.findings-emnlp.128/ [cite: 34]
* Xu, W., Chon, J., Liu, T., & Futrell, R. (2023). [cite: 35] The Linearity of the Effect of Surprisal on Reading Times across Languages. Findings ACL: EMNLP 2023, pp. 15711-15721. https://aclanthology.org/2023.findings-emnlp.1052/ [cite: 36]
* • Wilcox, E. G., Pimentel, T., Meister, C., Cotterell, R., & Levy, R. P. (2023). [cite: 37] Testing the Predictions of Surprisal Theory in 11 Languages. Transactions of the ACL, 11:1451-1470. https://aclanthology.org/2023.tacl-1.82/ [cite: 38]
* Oh, B.-D., Clark, C., & Schuler, W. (2022). Comparison of Structural Parsers and Neural Language Models as Surprisal Estimators. [cite: 39] Frontiers in Artificial Intelligence, 5:777963. https://doi.org/10.3389/frai.2022.777963 [cite: 40]
* • Pimentel, T., Meister, C., Wilcox, E. G., Levy, R. P., & Cotterell, R. (2023). [cite: 41] On the Effect of Anticipation on Reading Times. Transactions of the ACL, 11:1624-1642. https://doi.org/10.1162/tacl_a_00603 [cite: 42]
* Oh, B.-D., & Schuler, W. (2022). Entropy and Distance-Based Predictors from GPT-2 Attention Patterns Predict Reading Times Over and Above GPT-2 Surprisal. [cite: 43] Proc. EMNLP 2022, pp. 9324-9334. https://aclanthology.org/2022.emnlp-main.632/ [cite: 44]

2 [cite: 45]