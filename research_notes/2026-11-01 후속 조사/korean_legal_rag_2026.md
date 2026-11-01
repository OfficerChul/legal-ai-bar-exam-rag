# New Korean bar-exam / legal-RAG findings (mid-2025 → 2026-11), not in korean_benchmarks.md

Research date 2026-11-01. Already covered elsewhere and skipped: KBL, KCL-MCQA/EACL 2026, LRAGE, LBOX Open, KMMLU-Pro, Solar Open 2, K-EXAONE, SuperLawyer up to 82%.

## 1. Korean legal RAG / bar-exam work

**Lim & Park, IEEE Access 2026 — numbers from code repo** (github.com/LimEulYoung/legal_mcp; author-reported). 300 MCQs, 14th+15th exams (civil 140 / criminal 80 / public 80). Corpus: 193,276 judgments (incl. 29,730 헌재) + 5,474 statutes / 200,633 articles. Naive-RAG baseline = field-boosted BM25 + dense KNN, RRF (k=60, BM25 w=1.05), top-10 over 2,000-char case summaries (or top-5 × 5,000-char full texts); embedder unnamed.

| Model | Closed | Naive RAG | Agentic (5 MCP tools) |
|---|---|---|---|
| Claude Sonnet 4.5 (max think) | 54.0 | 82.7 | 92.7 |
| GPT-5.1 (high) | 50.0 | 83.7 | 95.3 |
| Gemini 2.5 Pro (budget 32k) | 64.3 | 90.3 | 75.7 |

Gemini "tool aversion": mean tool calls fell 4.29→2.98 as thinking budget grew; 10% of questions had zero calls. One documented failure: reasoning concluded option 2 but emitted option 3 (answer-mapping error). No open models tested; no per-subject table.

**jurisupport/korean-bar-exam-gpt6-sol-high (GitHub, runs 2026-09-23/25; self-reported, sealed-answer hashes).** GPT-6 Sol (reasoning high) on the 15th exam, 3 runs per subject, tools OFF vs ON (textbook search + korean-law-mcp + precedent search, bundled):

| Subject (n) | OFF mean | ON mean |
|---|---|---|
| 공법 (40) | 85.8% | 100% |
| 민사법 (70) | 80.5% | 95.7% |
| 형사법 (40) | 78.3% | 97.5% |
| Total (150) | 81.3% | 97.3% |

Civil questions 10, 23, 35 persisted as misses even with tools; a low-confidence (<0.70) re-review in a fresh session fixed 23 and 35. Tool use shrank run variance (OFF totals 119–127; ON 145–147). Caveats: provisional keys, no error taxonomy. [unverified beyond repo hashes]

**Vendor claims (no method):** SuperLawyer 150/150 on the 15th exam 선택형 (2026-06-24; 5.3M precedents, textbook licence, ensemble of commercial LLMs). LBOX AI 141/150 = 94% (2026-04-24).

**CALRK-Bench (arXiv 2603.26332, Mar 2026).** Korean legal 4-option MCQs: temporal validity of norms (100), information sufficiency (279), judgment-shift attribution (100). Qwen3-30B-A3B thinking vs instruct: TCR 0.53 vs 0.31; ISR 0.72 vs 0.68; JSA 0.27 vs 0.25. All models collapse when the pre-amendment norm applies (LLaMA 3.3 70B 0.00); accuracy falls as reasoning effort rises under partial information.

**TriBench-Ko (arXiv 2605.03792, May 2026).** Judicial-workflow risk benchmark; models struggle most with precedent retrieval. No numbers in abstract.

**KCC: Korean Civil Case Dataset for Legal IR (SIGIR 2026 resource, Cho et al.).** 38,372 civil decisions, 2,942 query–candidate pairs, expert 4-level graded relevance. Baselines reported but page blocked. Useful as a 민사 retriever eval set.

**LegalSearchLM / LEGAR BENCH (EMNLP 2025, arXiv 2505.23832).** Korean criminal case retrieval over ~1.2M cases, 411 crime types; generative retrieval of "legal elements" beats baselines by 6–20%. Criminal-only.

**"Beyond Case Law" (ACL 2026, arXiv 2604.06173, Korean group).** Statute-centric QA (fire-safety regs): graph-guided retrieval over article hierarchy "substantially" helps; dense (BGE-M3) > Qwen3-Emb-0.6B > BM25; domain-adapted models hallucinate more when evidence is missing.

**Dongjun blog series "법률 AI 검색 실험기" (Apr 2026, 2,336 Korean statute articles, 84 queries).** pplx-embed-v1-4b 30/31 recall@50 vs BGE-M3 28/31; recall@20 only 25/31 → "keep K generous". LLM query rewriting helped only weak embedders (0.6B: 6→9/11), neutral/hurt on the strong one, +5 s. A 2-pass "selector" over top-50 mattered more than model choice (GPT-5 mini 6/6 vs single-call 4/6); web search hurt.

**codingiswine/law11 (Korean statute RAG):** English ms-marco MiniLM cross-encoder dropped Top-1 66.7%→13.3%; multilingual mMiniLMv2 didn't beat raw vector order.

**Course material:** replicable/legal-AI has no code; no public student repos using bar_exam.xlsx found.

## 2. Calibration: is 69.8% high or low?
Frontier closed-book on 2025–26 exams: 50–64%; frontier naive hybrid RAG: 83–90%; GPT-6 closed 81%. KCL: Qwen3-32B 35.0 → 65.4 with gold precedents. So 69.8% with a Flash-class model and real retrieval is at the level 2025 small models reach with oracle evidence; ~13–20 points below what the same retrieval design yields for frontier models, implying headroom is mostly in evidence selection/ranking. No Qwen3.5/3.6/3.7 Korean-legal numbers exist.

## 3. Question-type techniques
No Korean paper measures 판례에 의함, ㄱㄴㄷ, 옳지 않은 것, 甲乙 normalisation, or Hanja handling. Closest analogues: JBE-QA (LREC 2026) decomposes Japanese MCQs into 3,464 T/F statements (Opus 4.1 reasoning F1 0.81–0.86; Civil/Penal hardest; few-shot helped proprietary but hurt open models). Shin (arXiv 2601.03144): one extra self-verification pass ("keep answer unless clear inconsistency") lifted GPT-4.1 on the 2024 Japanese bar 0.404→0.416 and 0.468→0.494 fine-tuned; multi-agent retriever pipeline did worse. "Sycophants in the Courtroom" (ACL 2026): models over-trust authoritative-looking but wrong retrieved text; larger models worse.

## 4. Embeddings/rerankers after kanana
- **ysmeta EVE-Embed-1.1-Legal (0.6B, from dragonkue/BGE-m3-ko) + EVE-Rerank-1.0-Legal (from bge-reranker-v2-m3-ko)**, Apache-2.0. Trained on 135k LLM-generated (query, precedent) pairs from 45k precedents; eval EVE-Bench-Legal-2.0 (6k queries, 59,786 precedents). nDCG@10: EVE-1.1 0.725 vs BGE-m3-ko 0.656 vs KURE-v1 0.648; + EVE-Rerank 0.772 vs +bge-reranker-v2-m3-ko 0.751. Precedents only; self-reported on own benchmark.
- **HUFS BAI Legal Embed 1B v0.1** (full FT of Nemotron-3-Embed-1B on 89,898 AI-Hub legal MRC pairs): nDCG@10 0.790→0.829 on own dev set; no public-baseline comparison.
- No third-party Korean legal retrieval leaderboard exists; KCC is the only expert-graded civil set.

## Techniques worth adding to the ablation ladder
1. Hybrid BM25+dense with RRF (k=60, BM25 w≈1.05), top-10 over ~2,000-char headnotes — the config that gave frontier models +29–33 points.
2. Swap embedder/reranker to EVE-Embed-1.1-Legal + EVE-Rerank-1.0-Legal; avoid non-Korean cross-encoders.
3. Second-pass self-verification in a fresh context, with explicit option-number→statement re-mapping.
4. Statute-structure retrieval for 민사소송법/절차 items: index with hierarchy (조→항→호, 조의2), expand to parent/neighbour articles.
5. Larger K + LLM selector rather than query rewriting; test temporal-validity cues (개정 전/후) given CALRK's collapse on pre-amendment norms.

## Sources
- https://github.com/LimEulYoung/legal_mcp ; https://github.com/LimEulYoung/lawful-mcp ; https://doi.org/10.1109/ACCESS.2026.3722717
- https://github.com/jurisupport/korean-bar-exam-gpt6-sol-high
- https://www.aitimes.com/news/articleView.html?idxno=212066 ; https://magazine.hankyung.com/job-joy/article/202606245647d
- https://www.gokorea.kr/news/articleView.html?idxno=864694
- https://arxiv.org/abs/2603.26332 (CALRK-Bench) ; https://arxiv.org/abs/2605.03792 (TriBench-Ko)
- https://doi.org/10.1145/3805712.3808594 (KCC) ; https://openreview.net/forum?id=8kpX6opcNpQ
- https://arxiv.org/abs/2505.23832 (LegalSearchLM) ; https://arxiv.org/abs/2604.06173 (Beyond Case Law) ; https://arxiv.org/abs/2604.25297 (LegalMidm)
- https://arxiv.org/abs/2601.03144 (Self-verification) ; https://arxiv.org/abs/2511.22869 (JBE-QA) ; https://arxiv.org/abs/2608.21409 (Sycophants in the Courtroom)
- https://huggingface.co/ysmeta/EVE-Embed-1.1-Legal ; https://huggingface.co/ysmeta/EVE-Rerank-1.0-Legal ; https://github.com/juho127/hufs-bai-embedding-models
- https://blog.dongjun.win/posts/legal-ai-search-02-embedding-model-benchmark/ ; .../legal-ai-search-03-llm-selector-benchmark/ ; .../legal-ai-search-04-query-rewriting-prerewriter/
- https://github.com/codingiswine/law11 ; https://github.com/replicable/legal-AI
