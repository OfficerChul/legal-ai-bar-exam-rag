# Statute-retrieval fixes for the Korean bar-exam RAG: new evidence (2025–2026)

Research date 2026-11-01. Scope: only material not already in `international_legal_rag.md` Q4 or `retrieval_components.md` "Hybrid fusion". Tags: [A] author/vendor-reported, [3P] third-party or official leaderboard.

Trigger: in the B1 baseline only 2.7% of retrieved documents are statute articles (123 of 4,500) although the model cites 687 distinct articles from memory.

## 1. COLIEE 2025/2026 statute tasks (new facts)

- **Official 2025 Task 3 table [3P]** (73 queries after one removed): JNLP_RUN1 F2 0.8365 (P 0.804, R 0.874); CAPTAIN.H2 0.8301; INFA 0.692; AIIR mpnet 0.667 (R 0.886, P 0.356); OVGU 0.60; UA generic embeddings (gte-large, all-mpnet) F2 0.25. Discrepancy: the UA team paper prints JNLP_RUN1 as 0.7829 on 74 queries, so the one removed query shifted scores ~5 pp; treat 2025 F2 values as ±0.05.
- **JNLP 2025 winning design** (per official overview abstract, full text paywalled): three stages — (1) instruction-tuned LLM + reranker for a high-recall candidate list, (2) cross-encoder-style LLM relevance classification per article, (3) ensemble vote across LLM outputs. No training-free numbers isolated. **Mizuno & Kano (FRAIM) placed 3rd** with a GNN over the statute hierarchy + cross-reference graph with contrastive learning; F2 not retrievable [A, press release].
- UA 2025 finding [A]: on statutes, any positive BM25 weight lowered F2 versus dense-only (0.198 hybrid vs 0.243 dense) — matches the Korean/Greek fusion result in the earlier notes.
- **Official 2026 Task 3 table [3P]**: NOWJ_run1 acc 0.951 / F2 0.222; JNLP1 acc 0.902 / F2 0.780; HUKBmix F2 0.945 (P 0.943, R 0.955) but acc 0.817; Bengo F2 0.924 / acc 0.829. Retrieval F2 and answer accuracy are decoupled; high-precision retrievers did not win on accuracy. **2026 Task 4**: DU 96.3; JNLP-3, IAI 95.1; RUG, UA 92.7; NOWJ-1 87.8. No JNLP/IAI 2026 system papers found.
- **XLaw-JP-27B (Oct 2026) [A]**, 511 COLIEE Civil Code statements: closed-book MCC 0.314 (acc 0.648) → own hybrid RAG 0.598 (0.795) → gold articles 0.641 (0.806). Retriever: BM25 + Ruri-v3 dense, Ruri reranker, restricted to the question's subject laws, plus **direct lookup of any article number named in the question and per-statement retrieval**; those two additions raised silver statute recall 0.395 → 0.502. Hybrid hit@3 0.890 on gold articles.

## 2. Citation-first / generate-then-retrieve

No 2025–2026 paper measures "LLM predicts article number → exact lookup" against dense retrieval. Adjacent evidence:
- **Closed-book article-number recall is coverage-dependent** [A]: Saudi PDPL vs GDPR (Jul 2026, n=120 Qs, 3 open models): GDPR direct article retrieval 94–100% correct; PDPL 6.5–40% correct, 60–77% fabricated, with 91% self-reported confidence ≥0.8. KBL STAT task (23–49%) says Korean statutes behave like PDPL, not GDPR. LegalCiteBench (2026) [A]: 21 LLMs score <7/100 on closed-book case-citation recovery, >94% misleading-answer rate.
- **Existence checks** [A, Ovcharov 2026]: same outputs scored as 15–21% hallucinated vs 0.1–1.1% depending on registry snapshot; existence lookup is a high-precision, low-recall fabrication detector, not a retrieval method.
- **What does work is generating content, not IDs**: KoBLEX ParSeR (Sep 2025) [A] — LLM writes "parametric provisions" as queries, BM25 top-100 → cross-encoder top-10 → LLM select; F1 59.4 vs 21.5 for one-shot retrieval (+37.9) on 226 Korean multi-hop Qs over 233k provisions; BM25 ≈ BGE-M3 on that pool. Removing rerank+select drops F1 48.7 → 27.6. GCSR (Jul 2026) [A]: trained generative retrieval over structured statute docids, H@3 0.522 vs fine-tuned dense 0.468 on STARD (requires training). LoT (2024) [A]: LLM keyword generation + constraint filters, F2 0.835 on COLIEE 2024, with severe over-selection (400 articles for 2 gold).

## 3. Multi-index / multi-source

No clean quota-vs-mixed-pool A/B in legal RAG. Indirect evidence that the two source types need different handling:
- **IL-PCSR (EMNLP 2025) [A]**, 936 statutes / 3,183 precedents, separate pools and separate k: BM25 F1 17.0 on statutes vs 33.3 on precedents; dense/GNN 32.9 on statutes vs 22.6 on precedents. A single mixed dense index therefore systematically favours whichever type the encoder likes — the 2.7% statute share is the expected outcome. GPT-4.1 reranking of top-20 statutes / top-10 cases gave 46.1 / 43.3.
- Multi-source sentencing RAG (Aug 2026) [A]: policy LLM emits a source tag and each source has its own retriever and k=3; disabling multi-source costs 3.2–4.2 acc points. No merged-pool ablation.
- New Mexico (ICAIL 2024, rev. 2025) [A]: per-source stores with topic routing beat one corpus; structured texts hit 70–80% top-10 even unchunked; chunking hurt them slightly.
- India partitioned RAG (Dec 2025): 40 synthetic Qs, no monolithic baseline — ignore.

## 4. Statute-text representation

- **Metadata prefix measured** [A, Brazilian, Oct 2026, 2 collections, 4 retrievers]: "core article + title/summary" vs raw article text, nDCG@10: jua-4B 0.297 → 0.392, text-emb-3-small 0.301 → 0.354, Qwen3-4B 0.269 → 0.340, BM25 0.255 → 0.341 (NormasTCU); gains of 0.01–0.06 on Ulysses. Full hierarchical chunking did not beat core+metadata and indexed 2.3× more units.
- **SearchFireSafety (ACL 2026, Korean) [A]**: prepends law title to every unit but does not ablate it. Structure-Aware Reranking along explicit citation links: Qwen3-0.6B R@10 48.7 → 53.3; BGE-M3 53.8 → 54.7 (R@50 72.8 → 74.6); explicit links hit 1-hop neighbours 0.156 vs 0.041 for kNN.
- **German BGB chunking (May 2026) [A]**, 21 strategies, 525 queries: section/subsection units best (R@10 0.46–0.47), significantly above contextual retrieval, RAPTOR, and fixed windows. **German KG (Oct 2026) [A]**: hierarchy-aware fine chunks 14.2 vs 4.2 token-efficiency recall over naive 100-word chunks; one-hop parent/citation expansion added little.
- Law → chapter → article navigation: only the KG paper tests it, with no accuracy win; treat as unproven.

## 5. Korean-specific

- **LawIRKo** = `on-and-on/lawgov_ir-ko` (~3.56k queries, single statute articles as positives, no paper).
- **KCC** = "Korean Civil Case Dataset for Legal IR" (Cho et al., ACM 2026): 2,939 query–candidate pairs, graded 0–3, precedents only — not statutes; full text 403.
- **KCC 2026 (the conference)**: only a Mediazen/KFTC paper on KG-based 법령 검색 for 약관 심사 (press release, no numbers).
- No other 2026 Korean statute-retrieval paper found beyond SearchFireSafety and KoBLEX; LegalSearchLM is case retrieval.

## Ranked fixes for "statutes never retrieved"

1. **Separate statute index with a fixed quota** (e.g., 6 headnotes + 4 articles, dense-only on the statute side, rerank each list separately). Effort: low. Evidence: moderate-indirect (IL-PCSR retriever asymmetry, multi-source ablation, NM routing, KBL rag_ps convention).
2. **Law-name + article-title prefix on each article, article-level units, 준용/인용 one-hop expansion.** Effort: low (re-index). Evidence: moderate (Brazilian +0.03–0.10 nDCG across 4 retrievers; SAR +1–5 R@10 on Korean statutes; German structural-unit result).
3. **Statute-phrased pseudo-provision query per option** (ParSeR-style: LLM drafts the rule the option tests, retrieve against the statute index, rerank, LLM select). Effort: medium, +1 LLM call/question. Evidence: moderate, author-reported (KoBLEX +37.9 F1; XLaw-JP per-statement retrieval +0.11 recall). Differs from HyDE by targeting statute wording and adding a select step.
4. **Citation router**: regex-match 제X조 / law names in stem and options → exact lookup; ask the LLM to predict only the governing *law name* as a metadata filter, never the article number. Effort: low-medium. Evidence: weak-moderate.
5. **LLM relevance filter after reranking** (JNLP 2025 stage 2). Effort: medium, latency cost. Evidence: moderate but confounded.

Not recommended on current evidence: hierarchical law→chapter→article navigation, RRF with BM25 on the statute side, trained generative retrieval.

## Sources
- COLIEE 2025 Task 3 results: https://coliee.org/COLIEE2025/results/task3
- COLIEE 2025 overview (ACM): https://dl.acm.org/doi/10.1145/3769126.3785016
- COLIEE 2025 proceedings: https://coliee.org/documents/Proceedings/2025-Proceedings.pdf
- COLIEE 2026 Task 3 / Task 4 results: https://coliee.org/COLIEE2026/results/task3 , https://coliee.org/COLIEE2026/results/task4
- FRAIM press release: https://ascii.jp/elem/000/004/315/4315758/
- XLaw-JP-27B: https://arxiv.org/html/2610.39227
- Saudi PDPL vs GDPR citation fabrication: https://arxiv.org/html/2607.11127
- LegalCiteBench: https://arxiv.org/html/2605.10186v1
- Citation Grounding Measures the Oracle: https://arxiv.org/html/2606.00898
- Who Checks the Citations: https://arxiv.org/html/2606.21155
- KoBLEX / ParSeR: https://arxiv.org/html/2509.01324
- Generative Chinese Statute Retrieval: https://arxiv.org/html/2607.11109
- Layer-of-Thoughts: https://arxiv.org/abs/2410.12153
- IL-PCSR: https://arxiv.org/html/2511.00268v1
- Multi-Source Retrieval for Sentencing: https://arxiv.org/html/2602.04690
- New Mexico hierarchical RAG: https://arxiv.org/html/2502.20364
- Domain-Partitioned Hybrid RAG (India): https://arxiv.org/html/2602.23371
- Brazilian structural segmentation: https://arxiv.org/html/2610.18622
- SearchFireSafety / Beyond Case Law: https://arxiv.org/html/2604.06173 , https://aclanthology.org/2026.acl-long.2112/
- Chunking German Legal Code: https://arxiv.org/html/2605.19806
- Structure-driven KG retrieval (German statutes): https://arxiv.org/html/2610.13695
- STARA: https://arxiv.org/html/2603.03300
- lawgov_ir-ko dataset: https://huggingface.co/datasets/on-and-on/lawgov_ir-ko
- KCC civil case dataset (paywalled): https://doi.org/10.1145/3805712.3808594 ; described in https://arxiv.org/pdf/2608.08514
- KCC 2026 Mediazen paper (press): https://www.newspim.com/news/view/20260701000406

Unreached: Springer COLIEE 2025 overview full text and KIS/JNLP 2025 papers (paywall); proceedings pages past p.33 (corrupt PDF); IRNLPUI 2025 paper; any JNLP/IAI 2026 system paper.
