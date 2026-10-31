# International Legal RAG and Bar-Exam Studies: What Was Built and What Was Measured

Reading notes (apply to all sections):
- "Closed-book" means no retrieved passage. "Gold" means oracle human-annotated passage.
- pp = percentage points.
- Confidence intervals (CIs) marked "my calc" are Wilson 95% intervals I computed from reported counts. They do not appear in the sources, and they are unpaired, so they cannot replace a McNemar test.
- ARXIV-2026 preprints (for example 2607.xxxxx, 2609.xxxxx) were read directly from the PDF text. Most are not peer reviewed.

## Q1. US MBE / bar exam studies with retrieval: corpus, gains, errors

### Takeaway
On open-corpus US bar questions, retrieval has produced gains from about zero to low single digits, and sometimes losses. Even oracle passages add only about 3 to 20 pp. First-stage recall on a roughly 857K case-law corpus is the main constraint (Recall@10 of 1 to 15% at baseline). A model that already scores about 76% closed-book was hurt by BM25 and agentic RAG in two independent studies.

### Cited Findings

**Closed-book baselines (no retrieval)**
- Katz et al.: GPT-4 scored 75.7% on the MBE against an NCBE student average of 68.0% and ChatGPT's 49.2%. Its UBE score was 297/400 (MBE 157, MEE 84, MPT 56). The paper reports results with "minimal prompting" and lists RAG only as future work. Per-subject scores were contracts 88.1, evidence 85.2, criminal 81.1, real property 79.7, constitutional 69.4, torts 64.9, civil procedure 61.1 — [Katz et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10894685/)
- Martínez replicated the MBE score but challenged the essay grading, estimating below the 69th percentile on the UBE. The MBE number itself stands — [law-ai.org summary, read via search result only](https://law-ai.org/re-evaluating-gpt-4s-bar-exam-performance/)

**Zheng et al. (Stanford RegLab), Bar Exam QA and Housing Statute QA, CS&Law 2025**
- Bar Exam QA has 1,195 historical MBE and 1,815 Barbri (held-out) queries, and 856,835 passages (gold passages plus caselaw). Annotation took about 6 months. Housing Statute QA has 6,853 Y/N queries over 1,837,403 statute passages (per-jurisdiction pools of 10,676 to 155,974) — [Zheng et al.](https://arxiv.org/html/2505.03970v1)
- Contamination warning from the authors: historical MBE questions appear in the MMLU training split, so models may have seen them. Barbri is the clean subset — [Zheng et al.](https://arxiv.org/html/2505.03970v1)
- Bar Exam QA aggregate Recall@10, baseline to structured-reasoning query expansion — [Zheng et al., Table 21](https://arxiv.org/pdf/2505.03970):

| Retriever | Baseline | + Structured reasoning |
|---|---|---|
| BM25 | 5.03 | 11.31 |
| E5-small-v2 | 5.30 | 10.02 |
| E5-base-v2 | 8.42 | 17.60 |
| E5-large-v2 | 7.00 | 15.86 |
| E5-mistral-7b | 15.25 | 14.03 |

- For E5-mistral-7b, Recall@100 moved 34.10 to 37.40 and Recall@1000 moved 56.28 to 60.73. Paraphrase expansion gave no gain or slightly hurt. Expansion gains are statistically supported with bootstrap CIs (BM25 +6.28 ± 0.99; E5-large +8.86 ± 1.16). E5-mistral's gains were not significant — [Zheng et al.](https://arxiv.org/html/2505.03970v1)
- Downstream Bar Exam QA accuracy — [Zheng et al., Tables 30-32](https://arxiv.org/pdf/2505.03970):

| Model | No passage | Best retrieved | Reasoning as pseudo-passage | Gold |
|---|---|---|---|---|
| Llama-3-8B | 37.84 | 42.82 (top-1, BM25 + reasoning); 44.98 (top-10, E5-base + reasoning) | 42.69 | 57.38 |
| Llama-3-70B | 52.22 | not evaluated | not evaluated | 68.80 |
| GPT-4o-mini | 49.73 | 50.23 (+0.50 pp) | 47.94 (-1.79 pp) | 62.76 |

- In the Llama-3-8B setup, "Top-10" selects the passage giving the maximum-confidence answer, so it is a form of answer-confidence reranking, not context stuffing — [Zheng et al., Table 30](https://arxiv.org/pdf/2505.03970)
- Statute task is much friendlier. On Housing Statute QA, Llama-3-8B moved 58.81 (none) to 70.26 (E5-mistral top-1) and 75.27 (gold). GPT-4o-mini moved 48.18 to 71.71 (+23.53 pp) and 77.98 (gold). Top-10 max-confidence (65.65 to 66.81) was worse than top-1 (67.30 to 70.26) in this task — [Zheng et al., Tables 33-34](https://arxiv.org/pdf/2505.03970)
- Authors' stated limit: "Improvement in retrieval performance (Recall@10) doesn't always translate to significant downstream improvements." With a gold ceiling of about 20%, a 10% retrieval gain is worth only about 2% in accuracy — [Zheng et al.](https://arxiv.org/html/2505.03970v1)
- Stated error mechanism: GPT-4o-mini "still struggles to reason over and apply both the retrieved and gold passages" on bar questions. Pseudo-passages confused it, "likely from distractors in the generated information" — [Zheng et al.](https://arxiv.org/html/2505.03970v1)

**LRAGE on Bar Exam QA (independent re-test)**
- Accuracy without RAG / with BM25 / with agentic RAG — [Park et al. 2025, Table 5](https://arxiv.org/html/2504.01840v2):
  - Llama-3.1-8B: 47.0 / 41.0 (-6.0) / 47.9 (+0.9)
  - Llama-3.1-70B: 76.1 / 68.4 (-7.7) / 61.5 (-14.6)
  - GPT-4o-mini: 48.7 / 51.3 (+2.6) / 51.3 (+2.6)
- Authors: "the off-the-shelf application of agentic RAG does not necessarily improve performance" — [Park et al.](https://arxiv.org/html/2504.01840v2)
- Conflict to note: Llama-3.1-70B no-passage is 76.1 here while Llama-3-70B is 52.22 in Zheng. These are different model versions and evaluation protocols, and I did not establish whether the question subsets match. Do not compare across the two papers — [Park et al.](https://arxiv.org/html/2504.01840v2); [Zheng et al.](https://arxiv.org/pdf/2505.03970)

**ARGUS (Bloomberg/UMass, 2026), MBE generalization experiments**
- Experiment A: 117 MBE questions, each with a gold passage in a closed pool of 100 short appellate excerpts, top-3, Claude Sonnet 5. Raw documents 85.47%, chunked 86.32%, event-graph 86.32%. All McNemar p > 0.68, and only 6 to 9 outcomes differ between any pair. Not significant. The authors report no no-passage baseline in this experiment — [Kannan et al.](https://arxiv.org/pdf/2609.30184)
- Experiment B: 100 MBE-style questions against the full 856,835-passage corpus, top-10, Claude Sonnet 4.5 — [Kannan et al., Tables 10 and 21](https://arxiv.org/pdf/2609.30184):

| Condition | Recall@10 | MCQ accuracy |
|---|---|---|
| No passage | n/a | 76% |
| BM25-RAG | 1% | 73% |
| E5-large-v2 | 1% | not reported |
| Hybrid Graph-RAG (rerank BM25 top-1000) | 8% | 72% |
| Gold passage | n/a | 79% |
| Oracle-document Graph-RAG, original | n/a | 75% |
| Oracle-document Graph-RAG, revised | n/a | 82% |

- The gold passage entered the BM25 top-1000 for only 8 of 100 questions, and graph reranking moved all 8 into the top 10. The 82% run changed scope, prompt and context together, so it is not an ablation — [Kannan et al.](https://arxiv.org/pdf/2609.30184)

**LaborBench / STARA (Stanford, CS&Law 2026), statute Boolean QA rather than MCQ**
- 1,647 binary questions on unemployment-insurance law across 50 states. The majority-class baseline is 0.50. Best standard RAG is 0.66 in Table 1, though the abstract says 70% (internal inconsistency). STARA reached 83%, or 92% after correcting omissions in the Department of Labor (DOL) ground truth. Westlaw AI reached 58% and Lexis+ AI 64%, both below standard RAG — [Afane et al.](https://arxiv.org/html/2603.03300); [abstract](https://arxiv.org/abs/2603.03300)
- STARA's design: preserves statutory hierarchy, augments provisions with definitions, cross-references and parent provisions, optional regex filters (which can cause false negatives), then a per-provision LLM relevance classification followed by a cited answer. Of 181 apparent false positives, 135 were valid provisions missing from the ground truth, 44 were reasoning errors, and 2 were wrong-state citations. There were 69 false negatives, 24 from two question types — [Afane et al.](https://arxiv.org/html/2603.03300)
- Runtime was about 20 minutes per batch of 5 questions per state — [Afane et al.](https://arxiv.org/html/2603.03300)

**Magesh et al. (Stanford, commercial tools)**
- First preregistered evaluation of legal RAG products: Lexis+ AI, Westlaw AI-Assisted Research and Ask Practical Law AI hallucinate 17 to 33% of the time. That is lower than general-purpose GPT-4 but contradicts vendors' "hallucination-free" claims — [Magesh et al.](https://arxiv.org/abs/2405.20362)
- A response counts as a hallucination if it is incorrect or misgrounded, meaning correct facts that do not apply to the case at hand — [secondary summary, search result only](https://blog.prevail.ai/rag-legal-ai-stanford-study/)

**Bar-question retrieval vs other legal benchmarks**
- Recall@10 (BM25 / E5-large-v2): Bar Exam QA 5.03 / 7.00; Housing lower bound 18.3 / 24.4; Housing upper bound 40.8 / 50.6; COLIEE (Task 1.1 case law) 38.1 / 32.7; CLERC 11.8 / 6.80 — [Zheng et al., Table 3](https://arxiv.org/html/2505.03970v1)

### Inferences
- Bar-question fact patterns are lexically distant from case-law passages, so BM25 and plain dense retrieval rarely find the gold passage in a huge corpus. Transfer: a closed statute corpus should be far easier than 857K case-law passages (compare COLIEE 2026 recall of 0.94 to 0.98 in Q4), but a hypothetical needing case law will behave like Bar Exam QA.
- The gold column is the number to measure first in the Korean project. If the gold-passage gain for your model is small, no retriever improvement can matter. Zheng's arithmetic (10% retrieval gain gives about 2% accuracy) is a planning rule, not a law, but it matches LRAGE and ARGUS.
- ARGUS B's differences (76, 73, 72, 79 on n=100) sit inside overlapping intervals: 76 [66.8, 83.3], 73 [63.6, 80.7], 79 [70.0, 85.8] (my calc). Neither the 3 pp loss nor the 3 pp gold gain can be called established on its own. The direction is meaningful only because LRAGE's 70B shows the same sign (-7.7, -14.6), though with an unreported sample size.
- Structured-reasoning query expansion is the best-supported retrieval upgrade: it needs no training, and it roughly doubled BM25 and E5 Recall@10. The strongest embedding (E5-mistral) did not benefit at top-10, so it should be retested with your own embedding model. Its downstream gain was at most about 5 to 7 pp on a weak Llama-3-8B and nil on GPT-4o-mini.

### Gaps
- I found no MBE study that combines an open-weight LLM of 70B or larger, a modern reranker and a controlled closed-book comparison on the Barbri held-out subset. The LRAGE sample size and exact subset for Bar Exam QA are not established in what I read.
- No study reported a significance test for no-passage vs retrieved passage on Bar Exam QA. ARGUS tested only retrieval conditions against each other in Experiment A.
- EvidenceRL (2026) uses retrieved evidence in a legal reasoning task, reporting faithfulness 32.8% to 67.6% on Llama-3.1-8B after RL training. I did not read its accuracy tables, and it involves training, so it is out of scope for a no-training project — [Tamo et al.](https://arxiv.org/abs/2603.19532)

## Q2. LexRAG, CLERC, LegalBench-RAG, Reuter et al., Magesh et al., Chinese and Japanese exam benchmarks, EU/Indian equivalents

### Takeaway
Across benchmarks, published retrieval is weak (Recall@10 about 33% on LexRAG; 48.3% Recall@1000 on CLERC). Corpus choice moved accuracy more than retriever choice, and rerankers were inconsistent. Which pipeline variant "won" often depended by a fraction of a point on the benchmark, and several tables have internal inconsistencies.

### Cited Findings

**LexRAG (Chinese multi-turn consultation; 1,013 dialogues of 5 turns; 17,228 candidate articles)**
- Abstract gives 17,228 articles; the body also says 17,728 — [Li et al.](https://arxiv.org/abs/2502.20640); [full text](https://arxiv.org/html/2502.20640)
- Winning retriever: GTE-Qwen2-1.5B + query rewrite, R@1 11.46, R@5 26.60, R@10 33.33, nDCG@10 22.81. Its margin over GTE + last query only is trivial (R@10 33.13). BM25 best R@10 is 21.28 (full context); BGE-base + rewrite 31.66; text-embedding-3 best 30.71 (full context). Feeding full history to dense models hurt (GTE R@10 33.13 to 29.93) — [Li et al., Table 3](https://arxiv.org/html/2502.20640)
- Generation, keyword accuracy for zero-shot / retriever / reference context — [Li et al., Table 4](https://arxiv.org/html/2502.20640):

| Model | Zero-shot | Retriever | Reference |
|---|---|---|---|
| Qwen-2.5-72B | 0.4083 | 0.4144 | 0.5324 |
| GLM-4 | 0.3671 | 0.3851 | 0.5310 |
| Llama-3.3-70B | 0.2758 | 0.2817 | 0.4677 |
| GPT-4o-mini | 0.3086 | 0.3405 | 0.4295 |

- LLM-judge scores were not reliably better under retrieval: Qwen-2.5-72B 7.24 to 7.09 and GLM-4 6.98 to 6.76, while reference context gave 7.37 and 7.17. No variance or significance testing is reported, and the judge is Qwen-2.5-72B, also the top generator — [Li et al.](https://arxiv.org/html/2502.20640)

**CLERC (US federal case law)**
- Zero-shot retrieval reached only 48.3% Recall@1000. GPT-4o had the highest ROUGE F-scores in analysis generation and also hallucinated the most — [Hou et al.](https://arxiv.org/abs/2406.17186)

**LegalBench-RAG (contracts and privacy policies)**
- Full: 714 documents, 79.7M characters, 6,889 queries (abstract says 6,858). All experiments used the mini version: 72 documents and 776 queries — [Pipitone & Alami, per arXiv](https://arxiv.org/html/2408.10343)
- Text-embedding-3-large, SQLite Vec, Cohere rerank-english-v3.0. "ALL" row: naive 500-character chunks reach R@64 76.39. RCTS (recursive splitter) without reranker reaches R@64 62.22 with P@1 6.41 vs 2.40. RCTS + Cohere reaches R@64 61.06, P@2 7.08 — [LegalBench-RAG](https://arxiv.org/html/2408.10343)
- Authors declare RCTS without reranker the winner, but that holds only at k of 1 to 2. Recall at k of 4 or more favors naive in the ALL row. Table 4's ALL row does not match its dataset rows, and Table 6 nearly duplicates Table 5, suggesting table errors. Treat "reranker did not help" as unproven — [LegalBench-RAG](https://arxiv.org/html/2408.10343)

**Reuter et al. 2025 (Summary-Augmented Chunking, NLLP 2025)**
- Standard RAG has Document-level Retrieval Mismatch (DRM) of over 95% on a 362-document ContractNLI pool. SAC prepends an about 150-character document summary to each chunk and is said to "effectively halve" the mismatch rate — [Reuter et al.](https://arxiv.org/html/2510.06999)
- LegalBench-RAG results averaged across k of 1 to 64 — [Reuter et al., Tables 1-2](https://arxiv.org/html/2510.06999):

| Setting | Precision | Recall | DRM |
|---|---|---|---|
| 500-char chunk, 150-char summary | 11.03 | 41.80 | 19.29 (best overall balance) |
| 500-char chunk, 300-char summary | 8.45 | 37.77 | 20.61 |
| 800-char chunk, 150-char summary | 7.76 | 42.93 | 34.96 |
| 200-char chunk, 150-char summary | 10.64 | 23.43 | 20.70 |
| + BM25 at 25% weight | 10.57 | 42.54 | 19.11 |
| + BM25 at 50% weight | 9.54 | 41.47 | 18.45 |
| + BM25 at 75% weight | 8.23 | 36.56 | 18.18 |

- A generic summary beat an expert-guided legal summary, except slightly at larger chunk sizes (no numbers in the text). Summaries came from gpt-4o-mini; gte-large was the best open embedding; OpenAI text-embedding-3-large was the strongest overall (no figures in the text) — [Reuter et al.](https://arxiv.org/html/2510.06999)

**Magesh et al.**: see Q1 — [Magesh et al.](https://arxiv.org/abs/2405.20362)

**LRAGE (5-component sweep; KBL, LegalBench, LawBench)**
- Corpus matters most. On LawBench 1-2 ACC, no RAG is 34.4, CAIL 34.8 (+0.4), zhwiki 31.8 (-2.6). On 3-3 F1, 27.2 / 41.2 / 22.8. Backbone interaction is large: internlm2-7b 39.4 to 24.6 (CAIL) and 25.8 (zhwiki); Qwen2.5-7B 29.4 to 54.5 and 45.0 on 1-2 ACC, while Qwen2.5 dropped on 3-3 (56.0 to 48.4) — [Park et al.](https://arxiv.org/html/2504.01840v2)
- LegalBench (knowledge subtasks): no RAG 51.3 / 69.4 / 54.7; wiki +8.1 / -0.7 / +5.2; cases +4.2 / +1.5 / -1.5; study materials +0.0 / +0.5 / +11.4. Column labels were garbled in my extraction, so I cannot name the subtasks — [Park et al.](https://arxiv.org/html/2504.01840v2)
- On LegalBench Tiny (only 10 instances per subtask), GPT-4o-mini + PoL-mini moved 64.9 to 55.6 (-9.3). The authors attribute this to input ordering; a reordered prompt gave +0.4 relative to the no-RAG diff prompt. Retriever sweep on the PoL subset: BM25 55.6, DPR 55.1, LegalBERT 60.4, LegalBERT-C 63.7, BM25 + reranker 55.1. Domain-tuned encoders beat generic encoders by about 5 to 8 pp — [Park et al.](https://arxiv.org/html/2504.01840v2)
- Korean cross-check from the same paper (the other researcher's scope, included only for continuity). KBL legal knowledge with Llama-3.1-8B: no RAG 23.9; legal corpus (KoPS) 31.0 at top-3, 33.5 at top-5; Korean Wikipedia about 15 (all configs hurt by 8.8 to 9.6 pp). Rerankers ranged from 29.4 to 33.0, none clearly better than bare BM25 — [Park et al., Table 6](https://arxiv.org/html/2504.01840v2)

**Chinese exam benchmarks, closed-book level today**
- JEC-QA original (2019-2020): best neural models about 28%, skilled humans about 81%, unskilled about 64% — [Zhong et al.](https://arxiv.org/abs/1911.12011)
- Search summary says Co-matching reached only about 32% even with all relevant evidence retrieved. I did not confirm this in the paper body — [liner review](https://liner.com/review/jecqa-legaldomain-question-answering-dataset)
- LegalOne 2026, Table 1, JEC-QA average: Kimi-K2-thinking 65.34, DeepSeek-R1 64.46, LegalOne-8B 62.36, Qwen3-235B 62.07, GPT-5 59.35, GLM-4.7 52.97, DeepSeek-v3.2 50.15, Qwen3-8B 44.61, Qwen3-4B 39.63, Qwen3-1.7B 28.13. LexEval average: Kimi 72.81, GPT-5 71.78, LegalOne-8B 71.19, Qwen3-235B 69.47. The paper does not state whether evaluation used retrieval, and my reading is that it did not — [Li et al. 2026](https://arxiv.org/html/2602.00642v2)

**Japanese exam benchmarks**
- JBE-QA (LREC 2026): 3,464 T/F items decomposed from 2015-2024 bar MCQ (Civil 1,998; Penal 811; Constitution 655), 26 models, F1 not accuracy. Best open-weight is Qwen2.5-72B at 0.707 zero-shot and Swallow-3.3-70B at 0.731 four-shot. Best overall is Opus 4.1 with reasoning at 0.814 zero-shot, 0.861 four-shot. Few-shot helped some models and hurt others (Llama-3.3-70B 0.678 to 0.620; LLM-jp-3.1-13B 0.582 to 0.244). No RAG tested — [Cao et al.](https://arxiv.org/html/2511.22869v1)
- COLIEE Tasks 3/4: see Q4.

**EU, German, Indian, Australian**
- German statutes (Prior et al. 2026): 312 expert-validated, time-sensitive QA pairs. On post-cutoff amendments, correct-outcome perfect score: ChatGPT-5.1 Vanilla 40.00, RAG-kNN 83.48, RAG-ToC 83.48; Claude Sonnet 3.7 Vanilla 24.35, RAG-kNN 86.96. Differences are significant (p<0.05) on all four metrics for both RAG methods vs Vanilla. RAG-ToC vs kNN is not significant. Temporal filter by fact date is the key component; removal caused a "substantial drop" with no number given — [Prior et al.](https://arxiv.org/html/2605.23497)
- EU legislation: a 2025 Aalborg master's thesis on MultiEURLEX found direct LLM use "outperforms the RAG variants because retrieval has low recall." Not peer reviewed, and the abstract has no numbers — [Aalborg thesis](https://projekter.aau.dk/when-llms-lie-building-observable-llmops-for-evaluating-eu-legislative-rag-from-gpu-poor-to-gpu-rich-2e2c8df6.html)
- India: frontier models consistently clear historical exam cutoffs and often match top scorers on objective screens, but none beat the top human on long-form reasoning. No RAG reported in the abstract — [Juvekar et al.](https://aclanthology.org/2025.nllp-1.26)
- NyayaRAG reports that statutes + retrieved cases "significantly" improve judgment prediction. I did not obtain numbers — [NyayaRAG, search snippet](https://aclanthology.org/2025.ijcnlp-long.92)
- Australia: Legal RAG Bench (4,876 passages, 100 hand-crafted questions, full factorial design). The embedder had the largest effect: Kanon 2 Embedder gave +17.5 correctness, +4.5 groundedness and +34 retrieval accuracy. LLM choice had a more moderate effect, and many "hallucinations" trace to retrieval failure — [Butler & Butler](https://arxiv.org/abs/2603.01710)

### Inferences
- Rank order of reliable levers across these papers: corpus relevance, then embedder or query reformulation, then chunking, then reranker (mixed). This ordering comes from comparing separate studies and was not tested head to head.
- Do not import LegalBench-RAG's "no reranker" verdict. It rests on contracts, a single Cohere model and tables with visible errors. COLIEE evidence in Q4 suggests reranking can help with article-level statutes, though that evidence is confounded.
- The SAC idea transfers cheaply to statutes as a deterministic header (statute name, chapter, article title) rather than an LLM summary. This is my extrapolation: SAC was tested on contracts, where documents are near-duplicates, and not on Korean codes.
- Legal RAG Bench's embedder result favors a product named in the paper. Verify author affiliation before relying on the size of that gain.
- Korean exam versions matter: Prior et al. makes "law as of exam date" a hard filter worth implementing, since past exam answers depend on the statute version then in force.

### Gaps
- Official COLIEE 2025 overview full text was unreachable (Springer redirect, ACM 403).
- CLERC dataset sizes and LegalBench-RAG per-k SAC tables were not obtained (the latter are figures only).
- I found no JEC-QA or LawBench study giving open-weight closed-book vs RAG accuracy on the full exam with a statistical test. LRAGE's LawBench numbers are the closest, and its 1-2 subtask is small-model only.
- LexEval and LawBench original benchmark papers were not read directly. Their numbers here come from LegalOne and LRAGE.
- I found no peer-reviewed EU-law MCQ RAG benchmark with numbers. Indian exam scores per model were not extracted.

## Q3. Does RAG help or hurt when the model already scores highly closed-book? Misleading retrieval and knowledge conflict

### Takeaway
The evidence favors "conditional harm." High closed-book models lost accuracy on legal exam-style questions with imperfect retrieval, while weak models and post-cutoff or statute-text questions gained. Partial context can score below no context at all. Only a small number of controlled studies exist, and sample sizes are small.

### Cited Findings

**Harm or no benefit at high closed-book baselines**
- Llama-3.1-70B on Bar Exam QA: 76.1 closed-book, 68.4 with BM25, 61.5 with agentic RAG. The weak Llama-3.1-8B (47.0) lost 6.0 with BM25 and gained 0.9 with agentic RAG — [Park et al.](https://arxiv.org/html/2504.01840v2)
- Claude Sonnet 4.5 on 100 MBE-style questions: 76% closed-book, 73% BM25-RAG, 72% Graph-RAG, 79% gold — [Kannan et al.](https://arxiv.org/pdf/2609.30184)
- "Statutory Myopia" (Zenodo preprint, April 2026, solo author at a school, not peer reviewed): 239 LegalBench cases, three tasks, GPT-5, DeepSeek R1 and Gemini 2.5 Pro, 4,302 trials. Ensemble majority vote fell from 0.87 to 0.78 (-9 pp) when statute text was supplied while controlling precedent was deliberately withheld ("Blacklist Protocol"). Hearsay fell -21 pp, because FRE 803 was retrieved without *Crawford v. Washington*. Textualist persona -12.1 pp; Legal Realist as little as -3.8 pp. I saw no significance tests or per-model numbers on the pages read — [Murugapandian](https://zenodo.org/records/19522950); [author's blog](https://kannan.bearblog.dev/reasoning-over-recall-why-giving-ai-the-law-can-make-it-worse-at-being-a-lawyer/)
- LexRAG: retrieved context lowered judge scores for its best models even though keyword accuracy rose slightly (see Q2) — [Li et al.](https://arxiv.org/html/2502.20640)
- EU legislative thesis: direct LLM beat RAG because of low retrieval recall — [Aalborg thesis](https://projekter.aau.dk/when-llms-lie-building-observable-llmops-for-evaluating-eu-legislative-rag-from-gpu-poor-to-gpu-rich-2e2c8df6.html)

**Partial context is worse than none (controlled)**
- SearchFireSafety (Korean statutes, included because it is the cleanest controlled test): 131 statutes, 4,467 units, 3,395 multi-hop MCQs. Zero-shot / partial context / full context — [Chae et al., Table 5](https://arxiv.org/html/2604.06173):

| Model | Zero-shot | Partial | Full |
|---|---|---|---|
| Qwen3-32B | 60.54 | 54.38 | 86.06 |
| Qwen3-8B | 56.32 | 51.34 | 79.46 |
| Exaone3.5-7.8B | 58.38 | 52.31 | 81.72 |
| HyperClovaX-14B | 65.13 | 42.97 | 84.47 |
| GPT-4o | 66.60 | 72.10 | 85.24 |

- The same study's domain-adapted (CPT) Qwen3 models improved on zero-shot and full context but declined under partial context. Wrong-answer rates under partial context ranged from 27.90 (GPT-4o) to 57.03 (HyperClovaX) — [Chae et al.](https://arxiv.org/html/2604.06173). This is a synthetic test where context is removed by design, so it is not an estimate of real retrieval.
- Zheng's pseudo-passage result: generated reasoning fed as context lowered GPT-4o-mini from 49.73 to 47.94 on Bar Exam QA, while raising it on Housing (48.18 to 68.51) — [Zheng et al.](https://arxiv.org/pdf/2505.03970)

**Where RAG clearly helps**
- Statute-grounded yes/no: Housing +23.53 pp (GPT-4o-mini) — [Zheng et al.](https://arxiv.org/html/2505.03970v1)
- Post-cutoff amendments: Sonnet 3.7 24.35 to 86.96; significance reported — [Prior et al.](https://arxiv.org/html/2605.23497)
- Gold context on a Civil Code entailment task reaches about 96% test accuracy (Q4), compared with JBE-QA zero-shot best open-weight F1 of 0.707. The metrics and item sets differ, so this is only suggestive — [Alshehri et al.](https://arxiv.org/pdf/2607.11400); [Cao et al.](https://arxiv.org/html/2511.22869v1)

**Noise channel inside a good pipeline**
- COLIEE 2026 Task 3: the 9-expert ensemble (86.6%) was worse than the single Qwen3-235B (91.5%) because retrieved distractor articles "confuse weaker ensemble members." On Task 4, with gold articles only, ensembles won — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- COLIEE 2026 error taxonomy (813 wrong traces out of 4,825): DeepSeek-R1 had the highest external-knowledge error rate at 19.3% of wrong traces, reasoning from articles not in the input. So conflict runs both ways: parametric knowledge can also override supplied text — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- LRAGE found prompt ordering alone could swing GPT-4o-mini by about 9 pp on a tiny sample, which is a warning about attributing small effects to retrieval — [Park et al.](https://arxiv.org/html/2504.01840v2)

### Inferences
- Design rule that follows: gate retrieval rather than always injecting it. Candidates include injecting only when retriever confidence is high, using a "use the context only if it applies; otherwise rely on your knowledge" instruction, and answering both closed-book and with RAG and arbitrating. None of these gates was tested in the legal studies I read, so treat them as hypotheses for your dev set.
- Measure a four-way baseline on the same questions: closed-book, retrieved, gold, and partial or distractor context. Report paired McNemar results. The distance between closed-book and gold gives the ceiling; retrieved below closed-book is the harm signal.
- Korean bar exam public-law and criminal-law questions likely have Crawford-like structures (statute modified by Constitutional Court or Supreme Court rulings). A statute-only corpus risks the same myopia. That is an analogy to a non-peer-reviewed result and needs testing.
- Evidence strength: the direct studies on high closed-book models have n of about 100 or unknown sample sizes. The Statutory Myopia design withholds precedent adversarially, so it overstates harm relative to ordinary retrieval. It shows a mechanism, not an expected effect size.

### Gaps
- I found no peer-reviewed legal study that directly tests knowledge-conflict rates (parametric vs context answer flip rates) on MCQ. The full Statutory Myopia PDF was not read, so its stats may exist there.
- I found no legal test of context-gating methods with numbers. General (non-legal) knowledge-conflict literature was not surveyed here.
- A Korean agentic RAG preprint claims GPT-5.1 54% closed-book to 95.33% agentic on 300 MCQ, with statute tools alone giving only 2.67 to 10.00 pp. I saw this only as a search-result summary and did not verify it. It conflicts with the trend above and should be checked by whoever covers Korean work — [ResearchGate listing](https://www.researchgate.net/publication/412158191_Agentic_RAG_for_Legal_Question_Answering_in_Civil_Law_Evidence_from_the_Korean_Bar_Examination)

## Q4. Winning COLIEE and legal competition designs: statute article retrieval plus entailment

### Takeaway
Recent statute-task winners are not elaborate: open-weight LLMs with article-focused prompts, few-shot or structured reasoning, and retrieval that is good enough. Model choice and voting across model families moved scores more than added retrieval machinery, and fine-tuning lost to zero-shot. Test sets are very small (73 to 101 questions), so a one or two question gap is noise.

### Cited Findings

**Task design**
- Task 3 retrieves Japanese Civil Code articles for bar-exam statements; Task 4 is Y/N entailment given gold articles. COLIEE 2026 Task 3 also asks for Y/N from retrieved articles and appears to rank on accuracy. Corpus 725 articles; 965 training queries; 82 test queries; gold labels 41Y/41N. Open models with a release cutoff are required (15 July 2025 for 2026; before July 2024 for 2025) to prevent test leakage — [Alshehri et al.](https://arxiv.org/pdf/2607.11400); [NOWJ 2025](https://arxiv.org/pdf/2509.08025)

**Year-by-year winners**

| Year | Task 3 winner | Task 4 winner | Design |
|---|---|---|---|
| 2023 | CAPTAIN F2 0.764 (P 0.733, R 0.800) | JNLP3 0.7822 (79/101); all-No baseline 0.5149 | Task 3: BERT and monoT5 checkpoint ensemble. Task 4: zero-shot prompt chosen from 56 candidates with flan-alpaca-xxl |
| 2024 | not obtained | CAPTAIN (per NOWJ) | Data augmentation + LoRA fine-tuning (per NOWJ's summary) |
| 2025 | JNLP_RUN1 F2 0.8365 (P 0.8037, R 0.8744); CAPTAIN.H2 0.8301 | KIS3 0.9041; CAPTAIN2 0.8219; JNLP002 0.8082 | Task 3: design not confirmed (see note below). Task 4: balanced few-shot prompting |
| 2026 | NOWJ_run1 accuracy 0.9512 (78/82), F2 0.2224; JNLP1 accuracy 0.9024, F2 0.7796 | DU1 and DU2 96.3% (79/82); JNLP-3 and IAI 95.1% (78/82) | See below |

Sources: [COLIEE 2023 overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC11026282/); [CAPTAIN 2023](https://arxiv.org/html/2401.03551); [NOWJ 2025](https://arxiv.org/pdf/2509.08025); [NOWJ 2026](https://arxiv.org/pdf/2607.16603); [Alshehri et al.](https://arxiv.org/pdf/2607.11400)

- Attribution caution: NOWJ 2025 describes JNLP and CAPTAIN as BERT checkpoint ensembles with LLM post-processing (JNLP: Mistral, RankLLaMA, Orca and Qwen by run; CAPTAIN: Flan T5 filtering, monoT5). Its citations appear to point to their earlier-edition papers, so this may not be their 2025 winning design — [NOWJ 2025](https://arxiv.org/pdf/2509.08025)
- Discrepancies. CAPTAIN's own paper lists F2 75.69 where the overview's Table 3 lists 0.764 and the overview's conclusion 0.757 — [CAPTAIN](https://arxiv.org/html/2401.03551); [overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC11026282/)
- COLIEE 2025 participation counts conflict across versions of the overview: 8 teams and 22 runs vs 6 teams and 16 runs for Task 3 (search summaries; full text not read) — [ACM](https://dl.acm.org/doi/10.1145/3769126.3785016); [ResearchGate](https://www.researchgate.net/publication/400986766_The_COLIEE_2025_Competition_on_Legal_Information_Extraction_and_Entailment_Overview_Discussion_and_Dataset_Expansion)
- NOWJ 2025 says 74 test samples, but 66 correct = 0.9041 implies 73 scored — [NOWJ 2025](https://arxiv.org/pdf/2509.08025)
- KIS's model is uncertain. Search snippets name both Swallow and a CyberAgent Llama-3.1-based Japanese model. KIS's use of balanced few-shot prompting is consistent across sources — [NOWJ 2026](https://arxiv.org/pdf/2607.16603); [search result for overview](https://dl.acm.org/doi/10.1145/3769126.3785016)

**COLIEE 2026 Task 3, what actually moved accuracy on the 82 queries**
- NOWJ: Qwen3-Embedding-8B dense top-20 articles, then an LLM with few-shot examples drawn from similar training queries. Run 1 added QRHead reranking + Qwen3-235B-A22B (78/82, 95.12%). Run 2 used no rerank + DeepSeek-R1-0528 (73/82, 89.02%). Run 3 used the same as Run 2 + three-prompt majority vote (73/82, identical). NOWJ attributes the +5 questions to reranking — [NOWJ 2026, Table 4](https://arxiv.org/pdf/2607.16603)
- DU: BM25 on character bigrams, top-10, regex cross-reference expansion (10 to 11-17 articles), Qwen2.5-72B. Runs: 2,400-character budget + structured JSON 65/82 (79.3%); top-5 single call 63/82 (76.8%); 3-way RRF (BM25, TF-IDF, BGE-M3) + Qwen-7B rerank + self-consistency 62/82 (75.6%). Retrieval recall was 0.94 to 0.98 across runs, and the authors call entailment the bottleneck. Of DU2's 14 errors, 12 were false positives — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- DU post-competition, same retrieved articles: Qwen3-235B + IRAC prompt 75/82 (91.5%), +12.2 pp over Qwen2.5-72B. The 9-expert vote reached 71/82 (86.6%). Authors: "model choice matters more than pipeline complexity" — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- Reasoning quality can decouple from citation quality. NOWJ_run1 won on accuracy with F2 only 0.2224, returning many articles beyond the gold set, and recall 1.0. JNLP1 had F2 0.7796 with accuracy 0.9024 — [NOWJ 2026, Table 4](https://arxiv.org/pdf/2607.16603)

**COLIEE 2026 Task 4, the winning entailment design (DU)**
- All open-weight and none fine-tuned: DeepSeek-R1, Llama-4-Maverick, Llama-4-Scout, Llama-3.3-70B, Qwen-2.5-72B, Qwen3-235B. Prompts in Japanese, each with an explicit debiasing line (about 50% Y / 50% N) and a checklist: requirements, exceptions and provisos, negation, quantifiers, logical conclusion. Variants: Standard, Concise, CoT Strict, IRAC, self-consistency (k=3, T=0.7) — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- Validation (258 questions, H30 + R01 + R02), individual experts 80.2 to 84.9%: best single 84.9, same-model 3-prompt vote 87.2, 5-expert cross-architecture 91.9, 9-expert plain vote 91.9, hierarchical meta-ensemble 93.0. Test: 96.3 (meta), 93.9 (plain vote). Cross-family pairs disagree on 17.5% of questions vs 11.4% within family. Plain majority beat all five learned stackers (85.3 to 90.3%) — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- DU3's expert subset came from exhaustive search on the same validation set, so 91.9 is optimistic — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- Fine-tuning lost: five configurations with up to 10,525 examples all fell below the 84.9% zero-shot expert (best ELYZA-8B LoRA 77.3; worst Qwen-2.5-32B QLoRA 52.8) — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)
- Error modes: Qwen3-235B negation detection failure 56.1% of its wrong traces; Qwen-2.5-72B negation interpretation failure 71.1%; Llama-3.3 false-positive bias 54.2% of errors. The final 3 test errors involved ただし provisos read as negating the main rule (2) and a すべての vs いずれかの quantifier miss (1) — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)

**Prompting is unstable across years**
- NOWJ 2026 Task 4 — [NOWJ 2026, Tables 5-6](https://arxiv.org/pdf/2607.16603):

| Run | COLIEE 2018 | 2019 | 2020 | 2026 test |
|---|---|---|---|---|
| Balanced few-shot (k=6Y+6N, retrieved by e5, DeepSeek-V3) | 0.8060 | 0.7909 | 0.8889 | 0.8780 |
| Pure zero-shot CoT | 0.7761 | 0.7818 | 0.9012 | 0.5000 |
| Hybrid routing (easy to few-shot, hard to CoT) | 0.9104 | 0.8273 | 0.9136 | 0.8049 |

- Routing won all three historical years and then lost on the blind test. NOWJ blames rigid CoT guardrails defaulting to "Incorrect" — [NOWJ 2026](https://arxiv.org/pdf/2607.16603)
- NOWJ 2025 dev: Qwen-2 few-shot 0.7227 (2023) vs 0.8623 (2024); Mixtral few-shot 0.8217 vs 0.7339. The authors call few-shot "inconsistent and unreliable." Official runs all landed at 54 correct (0.7397), including majority voting — [NOWJ 2025](https://arxiv.org/pdf/2509.08025)
- DU Task 2: single prompt change (select one vs select all) moved F1 0.343 to 0.555. Dev F1 0.764 fell to 0.338 on test because of label-count shift (1.22 vs 2.94 gold per case) — [Alshehri et al.](https://arxiv.org/pdf/2607.11400)

**Retrieval-specific findings for statute tasks**
- NOWJ 2025 Task 3: grid-weighted linear combination of three strong models (NV-Embed-v1, mE5-large-instruct, bge-reranker-large) F2 0.7702 beat LightGBM over all base models 0.7311 and query-similarity dynamic weighting 0.7069 — [NOWJ 2025](https://arxiv.org/pdf/2509.08025)
- CAPTAIN 2023: TF-IDF or BM25 top-150, then fine-tuned BERT or monoT5. Merging all sub-model articles lowered precision. Main-auxiliary ensemble (auxiliaries only add for questions the main model misses) was best on dev at F2 85.52. Its test F2 was 75.69, so dev overstated test by about 10 pp. Note this approach uses training — [CAPTAIN](https://arxiv.org/html/2401.03551)

**Other competition lessons outside statutes**
- COLIEE 2026 Task 1: BM25-only F1 16.50, hybrid features 27.56 (+11.06); RRF features dominated gain. Winning NOWJ MLP reranker with hand-built legal features (0.4220) beat fine-tuned Qwen3 rerankers (0.3880). Neither cross-encoder nor LLM reranking beat LightGBM for DU, owing to 512-token truncation — [Alshehri et al.](https://arxiv.org/pdf/2607.11400); [NOWJ 2026](https://arxiv.org/pdf/2607.16603)

### Inferences
- Confound: NOWJ Run 1 vs Run 2 differ in both reranker and LLM, yet F2 is identical (0.2224), which suggests the same 20-article set in a different order. NOWJ's credit to reranking is not separable from the switch to Qwen3-235B. DU's +12.2 pp from Qwen3-235B on fixed articles points to the model as at least a large part of it. A paired test on the Korean data should vary one factor at a time.
- Noise floor: 82-question test sets give wide intervals: 79/82 96.3 [89.8, 98.7]; 78/82 95.1 [88.1, 98.1]; 75/82 91.5 [83.4, 95.8]; 73/82 89.0 [80.4, 94.1]; 65/82 79.3 [69.3, 86.6]; 62/82 75.6 [65.3, 83.6] (my calc). Winning by one question (79 vs 78) is not meaningful. DU's 65 vs 62 "complexity hurts" finding is only 3 questions and is suggestive at best. The 2025 KIS margin of 66 vs 60 of 73 (90.4 [81.5, 95.3] vs 82.2 [71.9, 89.3]) still has overlapping intervals. DU's 79.3 to 91.5 was selected post-competition with released labels.
- Year-over-year improvement (0.78 in 2023, 0.90 in 2025, 0.96 in 2026) coincides with newer open models and changing test sets, so it cannot be attributed to pipeline design.
- Korean MCQ differs from COLIEE. COLIEE items are single statements with a nearly balanced label split, while Korean bar MCQs combine choices and often require reasoning over sets of statements. JBE-QA's decomposition into T/F items shows one route: decompose each option, judge separately, then recombine. COLIEE's entailment results apply at option level, not question level. The composition step is untested here.
- Transferable no-training recipe, ranked by evidence:
  1. Pick the best single open reasoning model first (largest measured gain).
  2. Use a Korean-language checklist prompt with exception (단서), negation and quantifier steps, a design modeled on DU.
  3. Use article-level units with regex cross-reference expansion (준용 and 조문 references); it costs little and comes from DU and STARA, though neither isolated its accuracy effect.
  4. Use dense or character n-gram BM25 hybrid at article level; Korean's agglutinative spacing makes the character bigram idea worth testing as an analogy.
  5. Add balanced few-shot examples drawn from past exams, but check across several exam years given NOWJ's instability.
  6. Add multi-model voting if several models are available: +4.7 pp cross-architecture over same-model on validation. Same-model prompt voting gave +2.3 pp at best in DU and exactly zero in NOWJ Run 3.
  7. Measure on multiple held-out years and avoid selecting configurations on the test years.

### Gaps
- COLIEE 2026 official overview, full Task 3 leaderboard and the JNLP and IAI 2026 system papers were not read. Winning descriptions come from participants' own papers and the competitors' tables.
- The COLIEE 2024 Task 3 winner and JNLP's actual 2025 Task 3 design were not obtained.
- NOWJ's recall of 1.0000 across runs alongside F2 of 0.2224 looks unusual, and the paper does not fully explain the metric's computation for this format. No study isolated cross-reference expansion's effect on accuracy.
- I found no competition results for EU or Indian statute-entailment tasks comparable to COLIEE. AILA and FIRE tracks were not searched in depth.
