# Beyond-baseline RAG techniques for the Korean bar-exam MCQ setting (research 2026-11-01)

Context: dense (arctic-ko) top-10 → Qwen 3.7 Flash, 69.8% vs 41.1% closed-book on 450 five-option MCQs; identical reruns flip ~20% of per-question answers, accuracy ±0.3pp. The 2026-10-31 notes already cover hybrid/RRF, cross-encoder rerankers (incl. LawIRKo numbers), chunking, HyDE/multi-query/CRAG/Self-RAG, basic self-consistency, option shuffling; not repeated here.

## 1. Agentic / iterative retrieval with reasoning models

- **Search-o1** (RUC, EMNLP 2025; QwQ-32B-Preview; author-reported). GPQA-Diamond: direct 58.1 → standard RAG (10 docs) 58.6 → ReAct-style RAgent 61.6 → Search-o1 63.6. Multi-hop QA EM: HotpotQA 34.2→45.2, 2Wiki 35.6→58.0, MuSiQue 10.6→16.6; single-hop NQ/TriviaQA roughly flat. No token-cost table.
- **Legal MCQ evidence is weak or negative.** L-MARS (Sep 2025, GPT-4o-mini, 594 Bar Exam QA): agentic search +0.7pp / −0.8pp; authors pivot to citation faithfulness. LRAGE (2025): off-the-shelf agentic RAG 47.0→47.9 for Llama-3.1-8B. AgenticRAGTracer (Feb 2026): failures from reasoning chains collapsing early or over-extending.
- **Cost multiplier:** AgenticRAG (May 2026, Claude Sonnet 4.5): 52.3K vs 20.4K tokens/query on BRIGHT (2.6×), up to 7.8× on FinanceBench. Realistic range 2.5–8× tokens.
- Takeaway: reliable gains on multi-hop open-domain QA, unproven on bar MCQs. Five-option items with per-option claims are closer to "5 single-hop lookups" than true multi-hop.

## 2. LLM-based and reasoning rerankers

- **Qwen3-Reranker** (Jun 2025, author-reported, top-100 from Qwen3-Embedding-0.6B): MMTEB-R 0.6B 66.4 / 4B 72.7 / 8B 72.9 vs bge-reranker-v2-m3 58.4; MLDR 70.2 vs 59.5. No per-language table. Only Korean legal numbers: LawIRKo (Qwen3-Reranker-8B 0.901 vs KURE-base 0.877).
- **Reasoning rerankers (English, BRIGHT nDCG@10):** Rank1 (CoLM 2025): BM25 14.8 → Rank1-7B 27.5 / 32B 29.4. ReasonRank (ACL 2026, listwise): over ReasonIR-8B 30.6 → ReasonRank-7B 35.7 / 32B 38.0, 2–2.7× faster than Rank1. On BEIR the gap shrinks (55.4 vs RankZephyr 54.1): reasoning rerankers pay off only on reasoning-heavy queries.
- **Generator-as-listwise-reranker (vendor, ZeroEntropy, Sep 2025, 17 datasets incl. legal):** gpt-4.1-mini listwise 0.713 nDCG@10 vs cross-encoder 0.777; LLM listwise cost 2–32× per token, latency 5–17×. CLERC 2024: off-the-shelf cross-encoders can hurt on long legal docs. No Korean/legal LLM-reranker result.

## 3. Reasoning-aware retrieval / query rewriting

- **ReasonIR** (Apr 2025): BRIGHT with GPT-4 reason-query rewrite: BM25 14.8→26.5, ReasonIR-8B 24.4→29.9. Downstream: MMLU 71.1 → 75.0 → 75.6 with rewrite; GPQA 31.3 → 38.4 → **35.4 with rewrite** (retrieval up, answers down). English-only.
- **ThinkQE** (EMNLP 2025 Findings): reasoning expansion with 3 PRF rounds (6 calls): BRIGHT-SE 17.0 → 34.9; works mainly with lexical retrievers.
- **Reason-ModernColBERT** (LightOn, vendor): English.
- Takeaway: large retrieval gains on reasoning-heavy queries, but retrieval gains do not translate 1:1 to MCQ accuracy.

## 4. Contextual retrieval, late chunking, multi-vector (Korean)

- **Anthropic (Sep 2024, vendor):** top-20 failure rate 5.7% → 3.7% (contextual embeddings) → 2.9% (+contextual BM25) → 1.9% (+rerank over top-150); 20 chunks > 10 > 5.
- **Independent 2025 replication (Merola & Singh):** contextual fusion+rerank nDCG@10 0.291→0.308 on NFCorpus subset; late chunking inconsistent and collapsed with BGE-M3 (nDCG@5 0.246→0.070). No Korean late-chunking evidence.
- **Korean multi-vector:** colbert-ko-en-v2 (149M, 2026) averages 0.806 on MTEB(kor,v2) retrieval vs arctic-ko 0.765, but on LawIR **0.718 vs arctic-ko 0.774** (Qwen3-Emb-8B 0.817). No reason to switch for legal.
- Headnotes are self-contained; for statutes, prepending 법명·편·장·조 titles is the cheap equivalent.

## 5. Variance reduction for MCQ with reasoning LLMs

- **Nondeterminism is normal:** Atil et al. (2024) 10 runs at T=0 on MMLU/BBH: accuracy swings up to 15pp per task; 14–100% of questions produce differing raw outputs. The observed 20% flip rate is consistent.
- **Majority vote (DeepConf, ICLR 2026, GPQA-Diamond):** pass@1 → cons@512: DeepSeek-R1-8B 62.8→72.5, Qwen3-32B 68.9→72.2 (+3.3). Most gain by k=8–16 (Blend-ASC). A COLM-2026 workshop paper: voting hurts per-question accuracy on most GPQA items for 7–8B instruct models while aggregate is flat — voting removes noise, not bias. MMLU-Pro (Jun 2026, 128 samples): only +1.5pp over majority with a smarter aggregator.
- **Logprobs over options:** first-token probabilities disagree with the text answer >60% for instruction-tuned models ("My Answer is C"); after a thinking block option logprobs are inflated and less calibrated (Fu et al. 2026). Not recommended as the decision rule.
- **JSON/format constraints:** stricter constraints degrade reasoning (Tam et al. 2024); two-stage "free reasoning then convert" preserves accuracy.
- **Reasoning effort (Reasoning Tax, Aug 2026):** MMLU-Pro medium→xhigh GPT-5.2 +1.5pp; GPQA high→xhigh +0.3pp; DeepSeek V4 Pro high→max −1.7pp. Medium/high captures almost all the gain.

## 6. Long context vs top-k and ordering

- **Levy et al. (EMNLP 2025 Findings):** at constant length, 2→20 docs cuts F1 5–20% for Llama-3.3/Gemma-2/GPT-4o; Qwen2.5 (7B & 72B) unaffected.
- **DOS RAG (EMNLP 2025):** same chunks re-sorted into document order beat score order at every budget on ∞Bench MC (GPT-4o 86.0→90.0 at 10K, 87.8→93.1 at 30K) and QuALITY (85.9→90.4 at 8K). Peak 10–30K tokens.
- **Databricks (2024, 13 models):** quality peaks at 16–64K; **Chroma Context Rot (2025, 18 models incl. Qwen3):** focused ~300-token context beats full 113K prompt; distractors hurt more than position. Anthropic: 20 chunks > 10.
- Takeaway: ~20 docs ordered by source (statute article order; headnotes grouped by case), not 50 unordered.

## Ranked shortlist (evidence-to-effort)

| # | Technique | Expected gain | Cost × (vs $0.36/run) | Evidence |
|---|---|---|---|---|
| 1 | Majority vote k=5 (7 if ties), apply to both arms of every A/B | +0.5–3pp; main value is cutting flips so McNemar sees ~2pp effects | 5–7× | Strong for noise, moderate for accuracy |
| 2 | Qwen3-Reranker-8B/4B over top-100 → keep 10–20 | unknown; largest upside | ~1.1× API (local reranker) | Moderate: best on LawIRKo; no end-to-end Korean MCQ number |
| 3 | Top-20, document-order presentation, statute hierarchy headers | 0–3pp | ~1.3× | Moderate |
| 4 | Reasoning-model per-option query rewrite before retrieval | 0–3pp; downstream mixed | 1.3–2× | Moderate for retrieval, weak for MCQ |
| 5 | Agentic search-then-reason loop | unknown; ≈0 on US bar MCQ | 2.5–8× | Weak/conflicting |

Not recommended now: late chunking, Korean ColBERT, option-logprob decision rule, strict JSON around reasoning, xhigh/max effort, 50-doc contexts.

## Sources
- Search-o1: https://arxiv.org/abs/2501.05366
- Test-time strategies for agentic RAG (ACL 2026 SRW): https://preview.aclanthology.org/ingest-acl/2026.acl-srw.41/
- AgenticRAG enterprise: https://arxiv.org/abs/2605.05538
- AgenticRAGTracer: https://www.alphaxiv.org/abs/2602.19127.md
- L-MARS: https://arxiv.org/abs/2509.00761
- LRAGE: https://arxiv.org/abs/2504.01840
- Qwen3 Embedding/Reranker report: https://arxiv.org/abs/2506.05176
- Rank1: https://arxiv.org/abs/2502.18418
- ReasonRank: https://arxiv.org/abs/2508.07050
- ZeroEntropy reranking (vendor): https://zeroentropy.dev/articles/should-you-use-llms-for-reranking-a-deep-dive-into-pointwise-listwise-and-cross-encoders
- LegalMALR: https://arxiv.org/abs/2601.17692
- CLERC: https://arxiv.org/abs/2406.17186
- ReasonIR: https://arxiv.org/abs/2504.20595
- ThinkQE: https://arxiv.org/abs/2506.09260
- DIVER: https://arxiv.org/abs/2508.07995
- Reason-ModernColBERT (vendor): https://blog.lighton.ai/blog-posts/lighton-unlocks-agentic-rag-with-new-sota-model-reason-moderncolbert
- Anthropic Contextual Retrieval (vendor): https://www.anthropic.com/news/contextual-retrieval
- Merola & Singh: https://arxiv.org/abs/2504.19754
- Late chunking (Jina): https://arxiv.org/abs/2409.04701
- colbert-ko-en-v2: https://huggingface.co/yjoonjang/colbert-ko-en-v2
- CRAwLeR: https://arxiv.org/abs/2606.21676
- Non-determinism at T=0: https://arxiv.org/abs/2408.04667
- DeepConf: https://arxiv.org/abs/2508.15260
- Blend-ASC: https://arxiv.org/abs/2511.12309
- When Self-Consistency Backfires: https://arxiv.org/abs/2608.11403
- Delegation vs majority on MMLU-Pro: https://arxiv.org/abs/2606.08098
- "My Answer is C": https://arxiv.org/abs/2402.14499
- "Look at the Text": https://arxiv.org/abs/2404.08382
- Let Me Speak Freely: https://arxiv.org/abs/2408.02442
- The Reasoning Tax: https://arxiv.org/abs/2608.26235
- More Documents, Same Length: https://arxiv.org/abs/2503.04388
- DOS RAG: https://arxiv.org/abs/2506.03989
- Databricks long-context RAG (vendor): https://www.databricks.com/blog/long-context-rag-performance-llms
- Chroma Context Rot (vendor): https://www.trychroma.com/research/context-rot
- U-NIAH: https://arxiv.org/abs/2503.00353
