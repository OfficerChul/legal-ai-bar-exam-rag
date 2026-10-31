# Answer Generation, Control and Evaluation for Korean Bar Exam MCQs under RAG (no model training)

Evidence tags: **[KR-LAW]** Korean bar or Korean legal; **[LAW]** other legal; **[GEN]** general QA. Depth tags: **(full text)** I read the tables or extracted paper text; **(abstract)** abstract or landing page only; **(snippet)** search-result summary only, so verify before quoting. "pp" means percentage points. Most 2026 items are arXiv preprints that are not peer-reviewed. Project statistics (61% "옳지 않은 것", 38% ㄱ/ㄴ/ㄷ, 94% case-law basis) come from the assignment, not from a cited source.

## Per-option retrieval and verification: option-level decomposition, claim verification, NLI, per-statement judgement, aggregation

### Takeaway
I found no study that measures per-option retrieval plus programmatic aggregation on Korean or any other legal MCQs without training, so the gain for this project is unmeasured. Indirect evidence is favourable: gold precedents add about 30 pp on the Korean bar while whole-question BM25 adds about 3 pp, which leaves a large retrieval gap, and claim-conditioned verification works where question-conditioned chunk filtering fails.

### Cited Findings
- **Knowledge gap is the largest lever [KR-LAW].** KCL-MCQA (283 five-choice items from the 2024 and 2025 exams, mean 3.9 expert-cited precedents per question, mean 4,631 tokens per precedent) averages 51.2→81.7 for Large Reasoning models, 37.5→70.6 for Small Reasoning, 43.3→70.7 for Large General and 28.9→47.9 for Small General when gold precedents are placed in context. Human pass line cited there is 68.7%. The authors note this assumes perfect retrieval — [KCL, Oh et al., EACL 2026](https://arxiv.org/abs/2512.24572) (full text).
- **Whole-question retrieval captures little of that gap [KR-LAW].** KBL used BM25 with the question as the query. GPT-4 on the 2024 bar: 48.1 baseline, 50.9 with precedents, 49.3 with statutes, 49.7 with both. By subject with precedents: civil 46.7→55.2, criminal 39.2→41.6, public 58.3→55.8. Precedents help Rule-type questions in civil and criminal, give no improvement on civil Application-type questions, and neither corpus helps public law — [KBL, Kim et al., EMNLP Findings 2024](https://aclanthology.org/2024.findings-emnlp.319/) (full text). Note the internal inconsistency: KBL prose gives Claude-3-sonnet −8.4 and Claude-3-opus −4.3 on the bar under RAG, while its table implies 33.5→18.8 and 41.0→32.1.
- **Option-wise evidence judgement, medical only [GEN].** MedJudgeRAG judges an evidence verdict for each option and then selects a knowledge strategy; it claims to beat vanilla RAG and parametric baselines on two medical MCQA sets, but it **requires supervised fine-tuning**, so it is out of scope as published — [MedJudgeRAG](https://arxiv.org/abs/2607.24838) (abstract). A third-party review reports up to +17.1 pp over vanilla RAG and warns that a hyperparameter was tuned on the test sets — [Pith review](https://pith.science/paper/2607.24838) (snippet, secondary).
- **Chunk verification against the whole question hurts multi-hop [GEN].** Per-chunk entailment AUC is 0.643, 0.523 and 0.560 on HotpotQA, 2WikiMultihopQA and MuSiQue, versus 0.951 on single-hop SQuAD. Gating drops Exact Match by 13.4, 6.2 and 11.2 versus no filtering, keeping only 1.2 chunks on average. Conditioning on the gold sub-question lifts later-hop AUC 0.546→0.840; an off-the-shelf Qwen2.5-7B decomposer given the top paragraph reaches 0.637 (31% of that ceiling), and decomposing without retrieval reaches 0.533 — [Kumar 2026](https://arxiv.org/abs/2608.00585) (full text; single independent author).
- **Isolated true/false judgement is a weak spot, especially for open-weight models [GEN].** On items models answered correctly in every option order, re-asking them as "T/F on an incorrect option" gave LLaMA 3 70B 41.7 (MMLU) and 42.3 (MedMCQA), LLaMA 3 8B 43.7 and 52.7, Mixtral 58.8 and 54.7, GPT-4o 73.0 and 80.2 — [Wang et al., COLING 2025](https://arxiv.org/html/2402.01349v3) (full table).
- **Statement-level format exists at scale [LAW].** JBE-QA decomposes Japanese bar MCQs from 2015–2024 into 3,464 true/false items and evaluates 26 LLMs — [JBE-QA, LREC 2026](https://aclanthology.org/2026.lrec-1.415/) (snippet). In a later study, statement-level MCC on the full set (3,460 items) with five retrieved passages was 0.586 for the untuned model (0.615 for the fine-tuned variant with voting) — [XLaw-JP-27B](https://arxiv.org/html/2610.39227) (full text via fetch summary).
- **Critique of decomposition concerns training, not inference [LAW].** Shin reports that GPT-4.1 fine-tuned on decomposed JBE-QA scored 64.0/175 on the 2024 Japanese exam against 92.3 for fine-tuning on the original format — [Self-Verification, Shin 2026](https://arxiv.org/abs/2601.03144) (full text). It does not test programmatic aggregation of per-statement verdicts.
- **Elimination [GEN].** Option-ID elimination using log-probabilities with debiasing lifted average MMLU-Pro accuracy from about 42.8 to about 48.9 and Qwen2.5-32B from 47.5 to 59.4 (no training). Column labels were lost in text extraction, so read these as approximate — [Zhu et al. 2025](https://arxiv.org/abs/2501.15175) (full text, partial).
- **Least-incorrect behaviour [GEN].** With an augmented MCQA+ set, MMLU accuracy fell 75.1→56.8 for LLaMA 3 8B, 78.9→60.2 for LLaMA 3 70B and 82.4→80.7 for GPT-4o — [Wang et al.](https://arxiv.org/html/2402.01349v3) (full table). Absolute judgement is much harder than relative choice for weaker models.

### Inferences
- Retrieve per option, but score relatively. Use per-option evidence and verdict confidence, then pick the option by rank across the five options rather than thresholding each at "true" or "false". The T/F-incorrect results suggest absolute verdicts from open-weight models will be biased toward acceptance.
- An exam statement is a nearly atomic claim, closer to the SQuAD setting (AUC 0.951) than to multi-hop. This supports statement-conditioned verification for Rule-type statements. It says less about Application-type questions, where the fact pattern in the stem must travel with each option.
- Do not drop chunks using an NLI gate. Use verification to weight or annotate evidence, given the −6 to −13 Exact Match gating penalty.
- Treat per-option as an A/B hypothesis, with whole-question RAG as the control. A realistic ceiling for an open-weight model is its KCL gold-precedent score, not the 95%+ in the unverified Korean agentic result below.

### Gaps
- No measured gain for per-option retrieval plus aggregation on legal MCQs without training.
- No Korean study of NLI-style claim verification. KoNLI or Korean legal NLI models were not investigated.
- KCL and KBL do not, in what I read, break down accuracy by negated or combination stems.

## Negated stems and combination questions: model weaknesses and fixes

### Takeaway
Weakness on inverted and joint-judgement formats is well evidenced, but I found no paired study that isolates "옳지 않은 것"-style stems or tests stem rewriting. Program-side aggregation is the logical fix and remains unmeasured; test it directly on your own data.

### Cited Findings
- **Joint formats are hardest [LAW].** Japanese bar, final fine-tuned 27B system, pooled 2024 and 2026: five-way "choose the correct pair" items earn 0.86 of points; true/false combination tables earn 0.33, because one wrong statement in four or five loses the option. Self-distillation added +0.08 on pairs and +0.17 on tables — [XLaw-JP-27B](https://arxiv.org/html/2610.39227) (fine-tuned system, so use the format contrast, not the level).
- **Format adherence and joint consistency [LAW].** Base GPT-4.1 few-shot scored 68.3/175; adding a one-step self-verification prompt ("modify only if clearly incorrect", output a number only) gave 76.3/175 and accuracy 0.390→0.416, with no training. Multi-agent with the same model scored 75.7 — [Shin 2026](https://arxiv.org/abs/2601.03144) (full text). One exam, closed model; significance not reported.
- **Inverted T/F [GEN].** 36.8–59.2 for open-weight LLaMA and Mixtral, 65.2–80.4 for GPT-3.5/4o family — [Wang et al.](https://arxiv.org/html/2402.01349v3).
- **Replacing the correct answer [GEN].** "None of the others" substitution drops accuracy by 10% to 92.5% depending on the model and dataset — [NOTO](https://arxiv.org/pdf/2502.12896) (snippet). "None of the above" as correct gives a 30–50% drop across 28 LLMs — [arXiv 2503.01550](https://arxiv.org/abs/2503.01550) (snippet).
- **Negation and answer leakage [LAW].** Sonnet 4.6 blind (options only) on a Ukrainian judicial exam scored 0.250 on 36 negation items and 0.416 on 161 others. The authors say the sample cannot confirm or exclude a negation effect. Blind accuracy overall was 0.383 (Haiku 4.5, chance 0.25); on the LEXam four-choice split, whose options only refer to statements in the stem, it was 0.228 (chance) — [Ovcharov 2026](https://arxiv.org/html/2608.15428v1) (full text).
- **Reformulation advice is qualitative [GEN].** A medical-education paper recommends free-response or multi-turn formats, without a tested stem-rewrite effect — [Sci Rep 2025](https://www.nature.com/articles/s41598-025-26036-7) (snippet).
- **Korean context.** KCL's illustrative item is a negated stem ("which is incorrect?") — [KCL](https://arxiv.org/abs/2512.24572); KBL displays the bar phrasing "옳지 않은 것은? (다툼이 있는 경우에는 판례에 의함)" — [KBL](https://aclanthology.org/2024.findings-emnlp.319/).

### Inferences
- **Arithmetic of joint judgement** (my calculation, assuming independent statement errors): statement accuracy 0.80 gives all-correct 0.512/0.410/0.328 for 3/4/5 statements; 0.90 gives 0.729/0.656/0.590; 0.95 gives 0.857/0.815/0.774. Even small statement-level gains compound on the 38% combination share.
- **Korean ㄱ/ㄴ/ㄷ questions are not the worst case.** Five listed subsets are a constrained code over 2^n truth assignments, closer to Japan's "choose the pair" (0.86) than to free tables (0.33). Decode them instead of voting on verdicts: score each listed subset by summed log-probability of its implied truth assignment and take the argmax. One wrong statement need not lose the question.
- **Negated stems.** Convert to a polarity-neutral task, for example judging each option against the evidence, then choose programmatically with argmin P(true). This removes polarity from the LLM's output step, the same design as the "exactly one false" constraint. Keep the original stem in the prompt to avoid losing scope qualifiers such as "판례에 의함".
- **Do a stem-type split in every report.** At 61% and 38% the mix can hide a large format effect; a prompt-level fix could be net-neutral overall and still strong on one type.
- **Run an option-only (blind) baseline** per model, as Ovcharov advises, before attributing gains to RAG. Option-only scores are not known for Korean bar items.

### Gaps
- No paired positive-versus-negated stem measurement on identical options in any legal benchmark I could find; same for measured stem rewriting.
- No legal measurement of log-probability subset decoding. The XLaw decomposition ablation exists, but I did not extract its numbers.
- Whether verdict log-probabilities from reasoning models are usable after a thinking trace is unverified.

## Query decomposition, HyDE, multi-query, RAG-Fusion, CRAG, Self-RAG, iterative or agentic retrieval

### Takeaway
Legal evidence supports reasoning-rollout query expansion for recall, mainly for lexical retrievers. Agentic RAG results conflict: +13 pp in one unverified Korean report but −14.6 pp to +2.6 pp in an off-the-shelf US bar test. Downstream gains are capped by the model's ability to use evidence.

### Cited Findings
- **Korean bar agentic RAG (unverified) [KR-LAW].** "Agentic RAG for Legal Question Answering in Civil Law" (Lim et al., 2026) reports 95.33% (286/300) on 2025–2026 exams, with naive RAG in the low 80s. Snippets conflict (82.67% versus 82.00%, plus an unlabelled 48.67%), and I could not retrieve the text (HTTP 403); model and setup unknown — [ResearchGate](https://www.researchgate.net/publication/412158191_Agentic_RAG_for_Legal_Question_Answering_in_Civil_Law_Evidence_from_the_Korean_Bar_Examination) (snippet only). Do not cite as established. It may rest on a closed model.
- **Off-the-shelf agentic RAG can hurt [LAW].** US Bar Exam QA, BM25 top-3, smolagents: Llama-3.1-8B 47.0 no RAG, 41.0 BM25, 47.9 agentic; Llama-3.1-70B 76.1, 68.4, 61.5; GPT-4o-mini 48.7, 51.3, 51.3 — [LRAGE](https://arxiv.org/html/2504.01840v2) (full table).
- **Retrieval component effects on Korean bar [KR-LAW].** LRAGE, 2024 exam (captions say 2024, appendix text says 2025). Llama-3.1-8B no RAG civil/public/criminal 27.1/17.5/27.5; KoPS BM25 28.6/35.0/12.5; plus cross-encoder 31.4/40.0/17.5; bge-m3 dense 15.7/27.5/15.0. GPT-4o 44.3/57.5/32.5 → BM25 KoPS 57.1/55.0/50.0. Korean Wikipedia as corpus: generally worse than KoPS. Dense retrievers underperformed BM25, attributed to lacking domain adaptation — [LRAGE](https://arxiv.org/html/2504.01840v2). Small model, 40–70 items per subject, so swings are noisy.
- **Structured reasoning rollouts (HyDE-like) [LAW].** Gain in Recall@10 on Housing Statute QA: +10.27 ± 1.08 BM25, +2.16 ± 1.15 E5-large-v2. CoT expansion improved retrieval on all models for Bar Exam QA. Using the rollout itself as a pseudo-passage reduced GPT-4o-mini's accuracy on Bar Exam QA. Gold passages give Llama 3 8B only a 20% gain, so the authors estimate a 10% retrieval gain gives about 2% downstream — [Zheng et al., CS&Law 2025](https://arxiv.org/abs/2505.03970) (full text). The generator was GPT-3.5.
- **HyDE and Multi-HyDE outside law [GEN].** Multi-HyDE beats HyDE and CRAG on retrieval measures on a human-evaluated ConvFinQA subset — [FinNLP 2025](https://aclanthology.org/2025.finnlp-2.3.pdf) (snippet). LightRAG reports a legal dataset with HyDE as a baseline, not exam answering — [LightRAG](https://aclanthology.org/2025.findings-emnlp.568.pdf) (snippet).
- **RAG-Fusion [GEN].** Manual evaluation only and no quantitative metrics in the abstract; some answers drift off-topic when generated queries are not sufficiently relevant — [Rackauckas](https://arxiv.org/abs/2402.03367) (abstract).
- **CRAG [GEN].** Lightweight retrieval evaluator, web-search fallback, decompose-then-recompose; no effect sizes in the abstract — [Yan et al.](https://arxiv.org/abs/2401.15884) (abstract). A practitioner guide notes the web fallback fits closed corpora poorly — [Atlan](https://atlan.com/know/advanced-rag-techniques/) (snippet, low authority).
- **Self-RAG** "trains" an LM with reflection tokens, so **as published it violates the no-training constraint** — [Asai et al.](https://arxiv.org/abs/2310.11511) (abstract).
- **Korean retrieval error share [KR-LAW].** Precedent selection was the primary error cause at 23.7% in a Korean criminal-procedure RAG study — [Seo & Utsuro, FEVER 2025](https://aclanthology.org/2025.fever-1.7) (snippet only; the landing page contains no numbers).

### Inferences
- **Rough throughput on this GB10** (my estimate; prior reasoning token use 1.5–16k per answer from the Zhang table, vLLM about 313 tok/s aggregate at 8 concurrent, ±30%): five per-option passes at 3k tokens each ≈ 48 s per question ≈ 2 hours per 150-question exam; three samples each ≈ 6 hours. Prefill near 6,000 tok/s means 18k tokens of precedents costs about 3 s. Thinking tokens, not retrieval or prefill, dominate. A local dev loop over many exam years needs a smaller subset or non-thinking screening.
- **Priority order for a closed Korean corpus:** BM25 + reranker baseline → per-option queries → CoT or structured rollouts as query only (not as evidence) → bounded iteration only if a first-round test shows missing citations. Agentic loops last. CRAG only as "evaluator triggers re-query" with web search removed, and the evaluator replaced with an untrained LLM or reranker score. Self-RAG reflection as untrained prompting is a different, unvalidated method.
- **The 94% case-law share favours precedent-specific retrieval,** consistent with KBL's Rule-type result, but public law may need separate tuning given KBL's null result there.

### Gaps
- No legal or exam head-to-head of HyDE, multi-query, RAG-Fusion, CRAG and iterative retrieval with the same model. LegalBench-RAG was not read.
- No measured local-model cost data per technique; estimates above are mine.

## Prompting: IRAC, legal syllogism, few-shot, CoT, self-consistency, thinking budgets, option-order shuffling, and Zhang et al. 2026

### Takeaway
Format prompts have small or inconsistent effects on capable reasoning models, and explicit CoT can harm small non-reasoning models on legal MCQ. Native thinking mode helps by low to mid single digits, up to 8.2 pp on KMMLU-Pro. Voting and shuffling matter mainly for mid-size and small models.

### Cited Findings
- **"Zhang et al. 2026" identification is uncertain.** Best match: Li Zhang, Grabmair, Gray and Ashley, CSLAW '26. Hierarchical legal reasoning, three tasks: Task 2 accuracy 64.82–92.09%, Task 3 11.46–33.99%; Qwen3 non-thinking scored 30.04% and 0.00%. Reasoning tokens correct versus incorrect (Task 2 / Task 3): gpt-oss-120b 1,568 vs 1,865 / 3,607 vs 4,077; Qwen3 thinking 9,246 vs 10,872 / 15,393 vs 16,134; GPT-5 3,081 vs 4,456 / 6,126 vs 7,355; Gemini Flash near-equal; Gemini Pro reversed. **Budgets were not varied**, so "longer is not better" is a cross-model and observational finding — [Zhang et al.](https://arxiv.org/abs/2510.08710) (full text via fetch summary). The task is structured factor-based reasoning, not MCQ. A separate "Zhang et al. 2026" on reasoning-mode failures is cited in [Bluebook paper](https://arxiv.org/pdf/2505.02763) (snippet); I did not confirm whether it is the same paper. **Coordinator should confirm which citation was meant.**
- **Thinking mode, open-weight, Korean professional exams [KR, including law].** KMMLU-Pro non-thinking → thinking: EXAONE 4.0 32B 60.01→67.67; Qwen3-235B 62.12→68.22; Qwen3-30B-A3B 52.33→60.52; Qwen3-32B 58.86→61.14; Qwen3-14B 53.02→60.18 — [KMMLU-Pro](https://arxiv.org/html/2507.08924v2) (full table). Thinking did not universally raise licence passes.
- **Thinking mode on Korean bar MCQ is smaller within family [KR-LAW].** Qwen3 235B Thinking versus Instruct: 41.5 vs 40.9 without evidence; 76.9 vs 74.2 with gold precedents — [KCL](https://arxiv.org/abs/2512.24572). Same family, one pair only, so weak evidence.
- **Thinking ablation, LSAT [LAW-adjacent logic].** N=1,037: GPT-5 98.8 on vs 95.5 off (+3.4 pp, p<.001); Claude Opus 4 97.9 vs 95.4 (+2.5 pp, p<.001). The effect is mostly in Logical Reasoning, and +0.2 pp on Reading Comprehension for Opus — [Ku 2026](https://arxiv.org/abs/2604.10034) (full text; ablation on closed models, near ceiling, not domain-knowledge-bound).
- **Prompt variants on reasoning models [LAW-adjacent].** No significant differences across prompt conditions on N=1,037; TOST within ±2 pp for 9/9 pairs for GPT-5 and Opus 4, 8/9 for Gemini 2.5 Pro and DeepSeek-R1. Small distilled models non-significant but equivalence not established (0/9) — [Ku 2026](https://arxiv.org/abs/2604.10034).
- **Explicit CoT and RAG on small models [LAW].** CaseHOLD (five-way): CoT −16.0 pp mean; per-model Qwen2.5-7B −37.2, Qwen3-A3B −32.0, Mistral-7B −25.2, Llama-3.1-8B −8.8, Claude 3.5 Haiku +19.2 (seed 42 only). Few-shot −0.5 pp on CaseHOLD and +1.2 pp mean across tasks. BM25 RAG −8.1; Qwen3-A3B 69.2→49.8 — [Small models study](https://arxiv.org/html/2603.25944v1) (full text). The same paper finds RAG and CoT help on ContractNLI (+4.9 to +8.5 pp), so the effect is task dependent.
- **IRAC and syllogism [LAW].** Legal Syllogism prompting beat baseline and CoT on zero-shot judgment prediction — [Jiang & Yang 2023](https://arxiv.org/pdf/2307.08321) (snippet). IRAC-style legal reasoning prompts boosted GPT-3.5 under zero-shot on COLIEE, with variation across test years — [Yu et al., ACL Findings 2023](https://aclanthology.org/2023.findings-acl.858.pdf) (snippet). Chain of Logic (few-shot, IRAC-inspired) is reported to beat CoT and self-ask on rule-based reasoning — [ACL Findings 2024](https://aclanthology.org/2024.findings-acl.159.pdf) (snippet). None tested on exam MCQ with RAG or modern reasoning models.
- **Self-consistency [LAW-adjacent and LAW].** SC@5 on LSAT N=1,037: frontier +0.4 to +1.7 pp with 89–95% unanimity (errors mostly repeat 5/5); DS-R1 Distill 7B +3.9 pp (98 gained, 58 lost); Distill Llama 8B +4.9 pp — [Ku 2026](https://arxiv.org/abs/2604.10034). Four-seed voting on the Japanese bar moved a fine-tuned 27B model from single-run means 115.0/105.0/115.8 to 129/120/130 out of 175; single runs vary 10–16 points across seeds — [XLaw-JP-27B](https://arxiv.org/html/2610.39227).
- **Option shuffling.** Older models: GPT-4 on Professional Law moved −12.7 / +12.1 pp by order, InstructGPT −24.9 / +25.7. Majority vote across 10 orders added +1.2 pp (GPT-4) and +5.7 pp (InstructGPT) on Professional Law. Abstract's "88 pp" appears to be a typo for 8.0 — [Pezeshkpour & Hruschka](https://arxiv.org/html/2308.11483) (full table). Modern reasoning models show no systematic position bias: all McNemar p>.5 at N=1,037; small models flip 25–30% of items, but symmetrically — [Ku 2026](https://arxiv.org/abs/2604.10034). Weak open-weight models can have position habits: Llama 3.1 8B answered "A" on 92% in a blind setting — [Ovcharov 2026](https://arxiv.org/html/2608.15428v1).
- **More effort can reduce legal accuracy.** A TUM/ICAIL 2026 study reports declining clause-legality accuracy with higher reasoning effort, attributed to over-strict reading of ambiguity — [TUM entry](https://www.cs.cit.tum.de/sebis/publications/2026/wa26b/) (snippet; my fetch returned only site navigation). On a rule-following legal benchmark, reasoning mode moved 42.2→47.5 — [Bluebook](https://arxiv.org/pdf/2505.02763) (snippet). General thinking-budget work is also mixed. HCX SEED 32B Think defaults `thinking_token_budget` to 500 — [model card](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B).

### Inferences
- **Default:** thinking on, short system prompt with an IRAC-style or "precedent rule → stem/option facts → conclusion" skeleton, no elaborate persona. Expect effects within about ±2 pp from wording on strong models; do not spend much tuning budget here.
- **Self-consistency is worth it mainly for mid-size models.** Korean candidates at 32B with KCL-level scores below 80 probably sit between LSAT frontier and small models, with non-trivial disagreement. Measure unanimity first: if it exceeds about 90%, voting cannot help much.
- **Shuffling is cheap to include as the source of diversity** for voting, and it doubles as a bias diagnostic. Remember to map ㄱ/ㄴ/ㄷ subset options back correctly.
- **Set thinking budgets explicitly,** then compare two levels on a dev set. Do not leave small vendor defaults, and do not assume more is better. Budget caps also limit total runtime.
- **Self-verification is a cheap untuned candidate:** low cost, one further pass, instruct "change only if clearly incorrect" and parse a strict format. Evidence is one closed model on one exam.

### Gaps
- No controlled thinking-budget sweep on Korean or bar-exam MCQ, and no open-weight sweep on legal MCQ.
- No IRAC versus syllogism comparison under RAG on bar MCQ, in Korean or otherwise.
- Few-shot effects on Korean bar questions are unmeasured.

## Temporal handling: law-change effects on old exams, date filtering, future-law leakage, temporal benchmarks, conflicts with gold answers

### Takeaway
Versioned retrieval filtered by an as-of date is the best-supported mitigation in non-Korean legal studies, with large effects. Korean-specific measurement of how many past bar items are affected by law change was not found and should be computed from this project's data.

### Cited Findings
- **German statutory QA [LAW].** 312 expert-validated synthetic items. Outcome-correct perfect-score rate: post-cutoff, ChatGPT-5.1 40.00 vanilla → 83.48 RAG; Claude Sonnet 3.7 24.35 → 86.96; pre-amendment, DeepSeek v3.2 37.17 → 50.44, Claude Opus 4.5 35.40 → 81.42; web retrieval much weaker (39.82–63.72 pre-amendment). Authors report that removing the temporal filter caused "a substantial drop" but publish no ablation number; retrieval method (ToC versus kNN) did not differ significantly post-cutoff, which they read as the timeframe mattering more than the method — [Asking For An Old Friend](https://arxiv.org/html/2605.23497) (full text). Small samples; DeepSeek gained least, a warning for open-weight models.
- **French tax [LAW].** Across 11 models on a deliberately all-model-hard track (209 items, 32,436 article versions): parametric 3.0% strict, RAG over current-version corpus 2.7%; static RAG retrieves the date-applicable version 0% of the time; end-to-end multi-version retriever 98.3%, oracle-article 99.1%, so the residual gap is first-stage recall. It names "future-law leakage" as a failure mode — [Cymbler et al., AI4Law@ICML 2026](https://arxiv.org/abs/2608.09393) (full text). Selection makes these extreme by design, and tax values are deterministic, so they are not transferable effect sizes for bar MCQ.
- **Chinese civil law [LAW].** 51,956 judgments. All nine models score above 0.70 on new-law cases and below 0.25 on old-law cases; 69–94% of weighted errors are Old-to-New; yet statutory-version probes score 0.88–1.00. Claude Opus 4.6 (max) 0.014 on old-law. Reasoning benchmarks correlate weakly (Spearman 0.146–0.189). **No-training hint effect:** GPT-5.4 (low) 0.082→0.444 weak hint and 0.456 strong hint; Qwen3-80B thinking 0.028→0.512 strong hint; Qwen3-30B thinking 0.020→0.450 — [When Do LLMs Apply the Wrong Law?](https://arxiv.org/html/2608.14610) (full text). Hint results cover few models.
- **Broader benchmark [LAW].** LexKairos: nine temporal sub-tasks on Chinese law; best model Gemini-3-Flash with notable limits — [LexKairos](https://arxiv.org/abs/2608.09106) (snippet).
- **Overruling and conflicting authority [LAW].** Accuracy on overruled-precedent understanding varied by year of the overruling case — [arXiv 2510.20941](https://arxiv.org/pdf/2510.20941) (snippet). Legal LLMs struggle to judge when retrieved citations mislead and over-trust authoritative false information, more so in larger models — [Sycophants in the Courtroom](https://arxiv.org/abs/2608.21409) (abstract). Reinforcement learning for temporal consistency exists but needs training — [Can LLMs Time Travel?](https://arxiv.org/html/2605.25920) (snippet).
- **Contamination reasoning [KR-LAW].** KBL analysed the 2024 exam because it was least likely in training data — [KBL](https://aclanthology.org/2024.findings-emnlp.319/). Model cutoffs: EXAONE 4.5 December 2024 — [card](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B); HCX SEED 32B Think May 2025 — [card](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B).
- **Corpus snapshot unstated in practice.** XLaw indexes "current text" of Japanese laws with no snapshot date, while testing 2024–2026 papers — [XLaw-JP-27B](https://arxiv.org/html/2610.39227). That is a concrete example of the leak risk.

### Inferences
- **Hard filter by exam date, for each item:** statute version in force at exam date; precedent decision date before exam date; exclude post-exam commentary, later overrulings, and other exam items whose date is later. Exam date is an objective, regex-free anchor, unlike the German fact-date extraction.
- **Hypothetical facts can carry their own dates** (for example 2020 events in a 2024 exam). Also expose the "applicable at time of facts" concept via a short hint, given the Chinese result that hints yield large gains at no training cost.
- **Gold policy:** treat the official answer at exam date as the gold for accuracy. Maintain a flagged list for items where (a) an applicable statute or precedent changed after the exam, or (b) the official answer was corrected. Report (i) as-published with as-of retrieval, (ii) excluding flagged items, and (iii) if the deliverable answers future exams, a current-law setup. Never score old items against a current-law corpus without flagging; a correct-under-current-law answer scored wrong is a measurement error, not a model error.
- **Parametric conflict:** in the prompt, tell the model the evidence date and to prefer dated evidence, then check whether its answer diverges from the closed-book one. Divergence is a useful audit signal.
- **Test on years after model cutoff if possible.** 2025–2026 exams are cleaner for models with cutoffs in or before 2024 to 2025; report results per cutoff-relative group.

### Gaps
- No Korean study quantifying the share of past bar items invalidated by law change, or the effect of date filtering on Korean bar accuracy. The German as-of filter ablation has no published number.
- No benchmark directly about future-law leakage on exam MCQ.

## Evaluation design: tune and test by year, McNemar, bootstrap CI, abstention and calibration when every question must be answered

### Takeaway
Use forward-in-time year splits and exact McNemar with cluster-aware bootstrap. One exam year of about 150 items detects only about 8–10 pp, so differences under about 4–6 pp need several test years. Abstention does not apply, but confidence can still route extra compute; I found no legal evidence quantifying that benefit.

### Cited Findings
- **Paired procedures.** McNemar chi-square, exact conditional binomial and mid-p are all calibrated within about 1.1 pp of alpha in simulations; paired bootstrap for graded metrics. Required N: N* = (z₁₋α/₂ + z₁₋β)² σ_D² / (p_A − p_B)², σ_D² = p_A q_A + p_B q_B − 2ρ√(p_A q_A p_B q_B), with ρ estimated empirically. Unpaired-to-paired shortcuts underestimate N* by about a factor of two in close comparisons. For clustered prompts, apply design effect 1 + (m̄ − 1)·ICC, with cluster bootstrap and leave-one-cluster-out checks. Correct with Holm or Benjamini–Hochberg — [Resolution Diagnostics](https://arxiv.org/html/2605.30315) (full text via fetch summary).
- **Applied example.** McNemar plus 10,000-resample bootstrap with Holm–Bonferroni — [ObjexMT](https://arxiv.org/pdf/2508.16889) (snippet). Simulated Type I error near nominal for McNemar, paired t and Wilcoxon — [Spark-LLM-Eval](https://arxiv.org/pdf/2603.28769) (snippet). LSAT paper shows exact McNemar plus TOST to claim equivalence, and warns that significance at N=1,037 can mean h<0.14 and negligible gains — [Ku 2026](https://arxiv.org/abs/2604.10034).
- **Run-to-run noise.** KCL-MCQA reports ±0.0 to ±3.2 across three runs — [KCL](https://arxiv.org/abs/2512.24572). Japanese bar single runs vary 10–16 of 175 points — [XLaw-JP-27B](https://arxiv.org/html/2610.39227).
- **Exam scale.** KBL bar-exam counts are 70 civil, 40 criminal and 40 public in a year; KCL pass line 68.7% — [KBL](https://aclanthology.org/2024.findings-emnlp.319/), [KCL](https://arxiv.org/abs/2512.24572). Japanese evaluation applies per-subject floors of 40%, a reminder to report subject floors if your target mimics a pass rule — [XLaw-JP-27B](https://arxiv.org/html/2610.39227).
- **Confidence signals are weak.** Frontier errors repeat with 89–95% unanimity, so vote share misses them — [Ku 2026](https://arxiv.org/abs/2604.10034). Longer thinking on incorrect answers holds for only 3 of 5 models and is small — [Zhang et al.](https://arxiv.org/abs/2510.08710). Overconfidence on perturbed legal contexts — [Sycophants in the Courtroom](https://arxiv.org/abs/2608.21409). Entropy rises with accuracy under temporal hints, so higher uncertainty need not signal worse answers — [Wrong Law](https://arxiv.org/html/2608.14610).
- **Filtering test items against one model does not generalise** — [Ovcharov 2026](https://arxiv.org/html/2608.15428v1).

### Inferences
- **Minimum detectable paired difference** (my calculation with the formula above, alpha 0.05, power 0.8, accuracy 0.70):

| Paired N | ρ=0.5 | ρ=0.7 | Single-system 95% half-width |
|---|---|---|---|
| 150 (one exam) | 10.5 pp | 8.1 pp | 7.3 pp |
| 283–300 (two exams) | 7.4–7.6 pp | 5.7–5.9 pp | 5.2–5.3 pp |
| 450 (three exams) | 6.1 pp | 4.7 pp | 4.2 pp |
| 1,000 | 4.1 pp | 3.1 pp | 2.8 pp |

  Estimate ρ on your own results. Most prompt effects above are below these limits, so most single-exam prompt comparisons are underpowered.
- **Suggested split:** old years for development; a later validation block (for choosing technique) with rolling-origin or leave-one-year-out; a locked final test on the latest exams (for example 2025–2026, overlapping KCL-MCQA's 2024–2025 only if you have reason to compare). Never tune retrieval or prompts on it, and keep gold-precedent KCL-style scores as a separate oracle arm: closed-book vs RAG vs oracle partitions retrieval failure from reasoning failure.
- **Cluster by exam year, subject and shared precedent/statute** for bootstrap. Year-level clusters will be too few for a stable cluster bootstrap, so report per-year results as well, not only pooled.
- **Multiple seeds:** report mean ± SD over at least 3 seeds and separately the vote result. For McNemar, compare a fixed seed pair or the voted result, and predeclare it.
- **A small comparison family:** predeclare a short ablation ladder (for example, closed-book → whole-question RAG → per-option → aggregation → voting), correct across it with Holm, and treat other comparisons as exploratory. Include stem-type and subject interactions as descriptive results, not new significance claims.
- **Abstention replacement:** forced choice makes selective-accuracy curves irrelevant to the final score, but calibration can trigger routing: low margin or vote disagreement leads to extra retrieval or sampling. Report coverage/accuracy curves only as diagnostics, and test routing as a tuned policy on validation years, measuring net accuracy per unit of compute. Prefer margin-based scores with per-option evidence, and check reliability diagrams before relying on them.

### Gaps
- No law-exam paper found that specifically validates temporal splits or estimates ICC across exam years.
- No evidence on calibration-routed gains for forced-choice legal MCQ.
- Whether Korean bar scoring has negative marking or subject floors was not verified in sources here.

## Open-weight LLM candidates for Korean reasoning (2026) and serving on aarch64 NVIDIA GB10

### Takeaway
Only EXAONE 4.0 32B has a direct, well-documented Korean bar result among realistic GB10-sized models. EXAONE 4.5 33B, mid-size Qwen (3.x) and quantized Solar Open are the shortlist to bake off. Use vLLM (or SGLang) for concurrent batch work and llama.cpp as fallback; Ollama serialises by default. No independent 2026 Korean legal head-to-head of newest models was found.

### Cited Findings

**Model evidence**

| Model | Korean bar: KCL-MCQA vanilla → gold precedents | KMMLU-Pro | Notes |
|---|---|---|---|
| Qwen3 235B Thinking | 41.5 → 76.9 | 68.22 | Best open-weight on KCL. Too large for GB10 at usable quant (my inference) |
| Qwen3 235B Instruct | 40.9 → 74.2 | 62.12 | |
| DeepSeek-R1 (671B) | 40.9 → 72.4 (truncated context) | 71.33 | Too large; best open-weight KMMLU-Pro in that study; 7/14 licences |
| Llama 4 Maverick | 43.3 → 72.3 | 68.10 | Too large |
| **EXAONE 4.0 32B (thinking)** | **36.4 → 72.3** | **67.67** | Passes 6/14 licences; best fit for size |
| Kimi K2 Instruct | 39.5 → 71.6 | n/a | Too large |
| A.X 4.0 | 49.1 → 71.3 | n/a | Best vanilla open-weight; Qwen-2.5-based, 78 on KMMLU reported by press ([Korea Herald](https://www.koreaherald.com/article/10566046), snippet) |
| DeepSeek-V3 | 37.3 → 69.3 | 60.77 | |
| Qwen3 32B (thinking) | 35.0 → 65.4 | 61.14 | Fits |
| gpt-oss 120B | 29.2 → 64.1 | n/a | Fits |
| HCX SEED Think 14B | 31.3 → 57.6 (truncated) | n/a | Fits; Essay lowest in class |
| Gemma 3 27B | 35.1 → 53.6 | 51.03 | |

Sources: [KCL](https://arxiv.org/abs/2512.24572) (full text); [KMMLU-Pro](https://arxiv.org/html/2507.08924v2) (full table). KMMLU-Pro has a 150-item 변호사 subset, but its per-model law scores are in an appendix I did not read. KCL finds best-in-class reasoning models were closed; Korean-specialised models led only in some general-class vanilla results.

- **Newer model cards (vendor-reported).**
  - EXAONE 4.5 33B: KMMLU-Pro 67.6, KoBALT 52.1, reasoning on by default, cutoff December 2024, licence "EXAONE AI Model License Agreement 1.2 - NC", 262,144 context. Recommends temperature 0.6 for Korean/OCR tasks, 1.0 for text-only input — [HF card](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B). Its 67.6 equals EXAONE 4.0's 67.67 in the independent table, so don't assume an upgrade on Korean professional knowledge.
  - Solar Open 100B: 102.6B total, 12B active, Upstage Solar License for weights. Card minimum 4×A100 80GB, but it links NotaAI INT4 and community quantisations; serving via vLLM, SGLang — [HF card](https://huggingface.co/upstage/Solar-Open-100B). Self-reported KMMLU 73.0, KMMLU-Pro 64.0, KBL 65.5 (+2.7 pp over gpt-oss-120b-high) — [Solar Open report](https://arxiv.org/abs/2601.07022) (full text).
  - HyperCLOVA X SEED Think 32B: custom licence, 128K context, cutoff May 2025, default thinking off with budget 500; recommends OmniServe with 4×A100 80GB (the card's hardware table says 3 GPUs/68 GB, inconsistent), and provides vLLM and SGLang instructions — [HF card](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B). Naver's report gives KMMLU 71.3 versus EXAONE 4.0 32B 75.2 — [HCX Think report](https://arxiv.org/abs/2601.03286) (snippet).
  - Qwen3.8-27B: untuned with four-seed voting and RAG scored 123/118 of 175 on the Japanese bar (pass marks 93/99), beating Gemma 4 12B 90/101 and two Japanese-specialised 32–33B models 100/92 and 96/82 (single runs) — [XLaw-JP-27B](https://arxiv.org/html/2610.39227). This is Japanese, and comparators weren't voted, but it shows a mid-size general model outperforming language-specialised ones in a law exam. Aggregator leaderboards (BenchLM, PromptQuorum) contain names I could not verify, and Artificial Analysis scores conflict across pages.

**Serving on GB10**

- **This machine (local check, 2026-10-31):** NVIDIA GB10, aarch64, 121 GiB total and 116 GiB available RAM, driver 580.173.02, CUDA 13.0; `docker` present; `vllm`, `ollama`, `llama-server`, `sglang` not on PATH. Container use is the obvious route.
- **Same-harness measurement [community, one operator, one prompt set, speed only].** vLLM 0.26.1rc1 dev. Single-stream / 8 concurrent tok/s: Qwen3-30B-A3B Ollama Q4 85.2/87.5, vLLM 4-bit 77.1/313.4; GPT-OSS-120B Ollama 42.1/42.5, vLLM 60.7/116–153; Gemma-4-26B-A4B vLLM with MTP 54.9/303.6. Concurrent results vary ±30%. Prefill about 6,000 tok/s up to 27k tokens — [NVIDIA forum](https://forums.developer.nvidia.com/t/measured-inference-benchmarks-on-a-single-dgx-spark-same-harness-across-ollama-llama-cpp-and-vllm-notes-data-published/379766).
- **vLLM limitations.** NVFP4 falls back to emulation at about 1.1 tok/s without FlashInfer CUTLASS kernels (77.1 with them), so check the logs. `--enforce-eager` dropped NVFP4 67→23 tok/s. NIM containers cap `gpu_memory_utilization` at 0.50, so about 75 GB models fail; plain `vllm/vllm-openai` recommended. Driver 590.x reported to deadlock during CUDAGraph capture; 580.x recommended. Page cache is not automatically returned; over-commit can stall the whole machine. Heavy-load shutdowns reported. About 117 GB usable; 273 GB/s bandwidth — [dgx-spark-recipes](https://github.com/SparkHostRu/dgx-spark-recipes), a community repo with a commercial pitch, checked 2026-10-20. NVIDIA's own playbook lists 64 GB/128 GB unified memory, but the fetched page didn't give image or memory details — [NVIDIA](https://build.nvidia.com/spark/vllm).
- **SGLang.** gpt-oss-120b MXFP4 50.5 tok/s single, 203.1 across 32 users (LMSYS, 2025-10-13); `lmsysorg/sglang:latest-cu130` listed as multi-arch — [dgx-spark-recipes](https://github.com/SparkHostRu/dgx-spark-recipes). EXAONE 4.5 needs a specific SGLang fork and transformers ≥5.8.0 — [EXAONE card](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B).
- **llama.cpp.** gpt-oss-120b 58.7 tok/s, 2,444 tok/s prefill; gpt-oss-20b 83.4 single and 473.6 across 32 users. Build with `-DCMAKE_CUDA_ARCHITECTURES=121a-real`. Disable mmap when loading is slow, at about 20 GB extra — [dgx-spark-recipes](https://github.com/SparkHostRu/dgx-spark-recipes). Listed as supported on the EXAONE 4.5 card through community quantisations — [card](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B).
- **Ollama.** `OLLAMA_NUM_PARALLEL=1` default; 8 concurrent equal to single-stream throughput; 41.1 tok/s for gpt-oss-120b and 1,169 prefill on 0.12.6; best for one user or quick runs — [dgx-spark-recipes](https://github.com/SparkHostRu/dgx-spark-recipes). CPU/GPU split can reduce throughput to about 16 tok/s — [ai-muninn](https://ai-muninn.com/en/blog/dgx-spark-vllm-vs-ollama-same-model) (snippet). No Ollama guidance for EXAONE 4.5 beyond linked quantisations — [card](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B).

### Inferences
- **Fit by parameter arithmetic (mine, not measured):** 4-bit is about 0.5 byte per parameter plus overhead, so 235–236B models need about 118 GB+ and will not fit comfortably in about 117 GB usable; 671B/400B/1T models do not fit. Solar Open at about 51 GB+ fits at INT4 but only with a working quantised path. 32–33B dense models fit at higher precision. KCL's mean per-question evidence near 18k tokens fits all contexts listed.
- **Bake-off shortlist, in order:** (1) EXAONE 4.0 32B and 4.5 33B (thinking), with the NC licence confirmed against project terms; (2) mid-size latest Qwen (Qwen3.x 27–35B); (3) Solar Open INT4; (4) HCX SEED Think 32B with explicit thinking budget; (5) gpt-oss-120b as a non-Korean control. Rank on 2–3 validation years with gold-precedent and retrieval arms before adopting any. Ensembling across models is possible but one large model at a time is the memory norm.
- **Serving plan:** vLLM container for eval at concurrency about 8, pinned image and driver 580.x; SGLang as second option, to be benchmarked on prompts with long shared prefixes; llama.cpp for models lacking NVFP4/4-bit paths; avoid Ollama for batch runs. Do not assume batched runs reproduce exactly; record seed, quant, engine, and commit in each run.
- **Quantisation confound:** engine and quant affect accuracy as well as speed, but the sources above measure speed only. Keep one fixed serving stack through a comparison, or treat stack as a factor.

### Gaps
- No independent Korean legal comparison for EXAONE 4.5, Solar Open, HCX 32B, Qwen3.5+/3.8 and Gemma 4.
- No measured accuracy loss from 4-bit/NVFP4 versus full precision on Korean legal MCQ.
- Availability of NVFP4 or MXFP4 checkpoints for Korean models, and reliability of `logprobs` with thinking parsers in vLLM or SGLang on aarch64, were not verified. These matter for option scoring.
- Seen only in search summaries, with the source page not pinned, so verify before use: K-EXAONE reported as 236B open weights; SGLang's advantage being prefix-cache reuse; PyPI mamba-ssm binaries failing on aarch64; some NVFP4 checkpoints lacking a fused MoE backend in vLLM; Ollama GGUFs not always loading in upstream llama.cpp.
- Licence fit depends on the project's use, which I don't know. Only licence names were collected for HCX and Solar, not their full terms.
