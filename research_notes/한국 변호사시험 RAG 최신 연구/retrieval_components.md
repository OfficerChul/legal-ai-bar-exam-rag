# Retrieval layer for Korean legal text: embeddings, sparse retrieval, reranking, chunking, fusion

Provenance labels used below:
- **[AUTHOR]** = the benchmark comes from the model's own authors or from a card that promotes the listed model.
- **[3P]** = third-party leaderboard or paper with no stake in the model.
- **[SNIPPET]** = I saw only a search summary, not the primary text. Verify before relying on it.

Access date for all sources: 2026-10-31.

## Newest Korean embedding results, especially legal tasks

### Takeaway
On the only third-party Korean leaderboard, the top legal (LawIRKo) scores are effectively tied: Qwen3-Embedding-4B 76.79, pplx-embed-v1-4b 76.44, snowflake-arctic-ko 76.38, PIXIE-Rune-v1.0 76.02. The two sub-1B models cost far less to run than the 4B models, so `dragonkue/snowflake-arctic-embed-l-v2.0-ko` and `telepix/PIXIE-Rune-v1.0` are the sensible defaults to test. But LawIRKo queries are templated from law title plus article name, so I found no benchmark of these current models on bar-exam-style questions or court decisions.

### Cited Findings

**ko-embedding-leaderboard v2 dense table [3P].** The metric is the mean of NDCG@5 and NDCG@10, from a customised MTEB with some datasets modified. Models are loaded as described on Hugging Face, with any stated query fix applied — [README](https://github.com/OnAnd0n/ko-embedding-leaderboard/blob/main/README.md). The raw README shows no update date; a summary post is dated 2026-07-26 — [PyTorch KR](https://discuss.pytorch.kr/t/ko-embedding-leaderboard/11416).

| Rank | Model | LawIRKo | AutoRAG | Ko-StrategyQA | PublicHealthQA | WebFAQ | SQuADKor | MIRACL-HN | Avg |
|---|---|---|---|---|---|---|---|---|---|
| 1 | perplexity-ai/pplx-embed-v1-4b | 76.44 | 82.27 | 82.25 | 89.54 | 89.51 | 93.91 | 65.6 | 82.79 |
| 2 | dragonkue/snowflake-arctic-embed-l-v2.0-ko | 76.38 | 90.64 | 79.69 | 82.56 | 85.98 | 94.34 | 65.38 | 82.14 |
| 3 | telepix/PIXIE-Rune-v1.0 | 76.02 | 89.39 | 79.54 | 83.18 | 85.5 | 94.43 | 62.93 | 81.57 |
| 4 | Qwen/Qwen3-Embedding-4B | 76.79 | 83.04 | 81.89 | 86.54 | 84.16 | 90.12 | 67.06 | 81.37 |
| 5 | nlpai-lab/KURE-v1 | 73.22 | 86.66 | 79.2 | 81.1 | 85.05 | 93.35 | 66.75 | 80.76 |
| 6 | jinaai/jina-embeddings-v5-text-small | 74.01 | 82.52 | 80.06 | 86.24 | 84.2 | 88.91 | 66.12 | 80.29 |
| 7 | Snowflake/snowflake-arctic-embed-l-v2.0 | 74.89 | 83.60 | 79.57 | 80.78 | 85.45 | 90.95 | 64.75 | 80 |
| 8 | BAAI/bge-m3 | 70.72 | 82.32 | 78.58 | 80.69 | 84.14 | 90.07 | 68.59 | 79.3 |
| 12 | Qwen/Qwen3-Embedding-0.6B | 71.48 | 81.51 | 75.55 | 78.51 | 80.54 | 84.53 | 59.03 | 75.88 |

Ranks 9–11 are omitted above: embeddinggemma-300m (LawIRKo 67.5, avg 78.19), harrier-oss-v1-0.6b (69.09, 77.49), multilingual-e5-large-instruct (73.38, 77.27).

**What LawIRKo actually tests.**
- The corpus is official legal texts (statutes, acts, regulations), with one document per article. Queries are derived from law title plus article name, for example "건축법에 명시된 법률 중에 '기술적 기준'에 대해 설명하고 있는 세부 항목은 무엇입니까?" Annotations are "derived" and the licence is MIT — [MTEB task definition](https://raw.githubusercontent.com/embeddings-benchmark/mteb/main/mteb/tasks/retrieval/kor/law_ir_ko.py).
- The test split has 3,563 queries — [reranker-simple-benchmark](https://github.com/jungzuna/reranker-simple-benchmark).

**Model specifications.**

| Model | Dim | Max length | Licence | Source |
|---|---|---|---|---|
| KURE-v1 | 1024 | 8192 | MIT | [card](https://huggingface.co/nlpai-lab/KURE-v1) |
| BGE-M3 | 1024 | 8192 | MIT | [card](https://huggingface.co/BAAI/bge-m3) |
| snowflake-arctic-embed-l-v2.0-ko | 1024 | 8192 stated, but trained at 1300 tokens | Apache-2.0 | [card](https://huggingface.co/dragonkue/snowflake-arctic-embed-l-v2.0-ko) |
| PIXIE-Rune-v1.5 | 1024 | 6144 | Apache-2.0 | [card](https://huggingface.co/telepix/PIXIE-Rune-v1.5) |
| Qwen3-Embedding-0.6B | up to 1024 (MRL from 32) | 32K | Apache-2.0 | [card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Qwen3-Embedding-4B | up to 2560 (MRL from 32) | 32K context; example code uses 8192 | Apache-2.0 | [card](https://huggingface.co/Qwen/Qwen3-Embedding-4B) |
| pplx-embed-v1-4B | 2560, native int8 (binary option) | 32K | MIT | [card](https://huggingface.co/perplexity-ai/pplx-embed-v1-4b) |
| jina-embeddings-v5-text-small | 1024 (Matryoshka 32–1024) | 32768 | **CC-BY-NC-4.0 (non-commercial)** | [search summary](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) for dim and length; [HF API](https://huggingface.co/api/models/jinaai/jina-embeddings-v5-text-small) for licence |

PIXIE-Rune-v1.0 is listed as Apache-2.0 by the [HF API](https://huggingface.co/api/models/telepix/PIXIE-Rune-v1.0). I did not separately confirm its dimension or maximum length.

**Long-document caveat, relevant to 이유 sections.**
- The arctic-ko card warns that performance may degrade on long documents and recommends other models above about 1300 tokens or 2500 characters — [card](https://huggingface.co/dragonkue/snowflake-arctic-embed-l-v2.0-ko).
- MultiLongDocRetrieval NDCG@10 **[AUTHOR]**: gte-multilingual-base 0.484, KURE-v1 0.475, arctic-ko 0.446, BGE-M3 0.430, Qwen is absent from that table, jina-v3 0.305 — [same card](https://huggingface.co/dragonkue/snowflake-arctic-embed-l-v2.0-ko).

**Other Korean benchmarks.**
- KURE-v1 card, multi-benchmark average at top-10 **[AUTHOR]**: Recall 0.797 and NDCG 0.695 for KURE-v1, Recall 0.792 and NDCG 0.687 for BGE-M3, Recall 0.729 and NDCG 0.617 for OpenAI text-embedding-3-large. The card labels every metric column "top1" even under the top-10 heading, which looks like an error — [card](https://huggingface.co/nlpai-lab/KURE-v1).
- The arctic-ko card ranks itself first at 0.7404, ahead of KURE-v1 0.7277, BGE-M3 0.7242 and Qwen3-0.6B 0.6762 **[AUTHOR]** — [card](https://huggingface.co/dragonkue/snowflake-arctic-embed-l-v2.0-ko).
- PIXIE-Rune-v1.5 card, MTEB(ko) NDCG@10 **[AUTHOR]**: PIXIE-Rune-v1.5 0.7651, v1.0 0.7603, PIXIE-Spell-v1.5-0.6B 0.7717, Qwen3-8B 0.7839, llama-embed-nemotron-8b 0.7813, BGE-M3 0.7483, OpenAI text-embedding-3-large 0.6646. Its "#1 under 600M" claim is the vendor's. v1.5 and Qwen3-8B do not appear in the leaderboard's dense table as captured above — [card](https://huggingface.co/telepix/PIXIE-Rune-v1.5).

**Real Korean statute QA, independent of model vendors [3P].** "Beyond Case Law" (SNU; 4,467 statutory and administrative documents, averaging 103 words; 876 real expert QA pairs from the National Fire Agency portal, so the domain is fire-safety regulation):

| Retriever | Recall@10 | Recall@20 | Recall@50 | nDCG@10 |
|---|---|---|---|---|
| BM25 (Jamo-decomposed) | 23.39 | 30.40 | 40.63 | 16.95 |
| Qwen3-Emb-0.6B | 48.70 | 57.72 | 69.02 | 33.02 |
| BGE-M3 | 53.77 | 61.66 | 72.79 | 37.67 |
| BGE-M3 fine-tuned on domain data | 57.25 | 66.65 | 75.19 | — |
| BGE-M3 + citation-graph rerank (SAR) | 54.70 | 62.86 | 74.57 | 38.05 |
| Fine-tuned BGE-M3 + SAR | 58.37 | 67.11 | 76.30 | — |

Source: [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173). SAR is the authors' own method, so that row is **[AUTHOR]**.

**Korean bar exam with RAG (LRAGE/KBL) [3P for the embedding models].** 2024 exam, Llama-3.1-8B, top-3 documents, Korean precedents and statutes (KoPS) with **each judgment indexed as a single document**. Accuracy % (no RAG: civil 27.1, public 17.5, criminal 27.5):

| Retriever | Civil | Public | Criminal |
|---|---|---|---|
| BM25 | 28.6 | 35.0 | 12.5 |
| mE5-L dense | 21.4 | 27.5 | 15.0 |
| bge-m3 dense | 15.7 | 27.5 | 15.0 |

Source: [arXiv 2504.01840](https://arxiv.org/pdf/2504.01840).

**Korean case retrieval at scale (LEGAR BENCH, EMNLP 2025).** Pool of 1.2M criminal cases. Standard P@5: BM25 0.51, Contriever 0.48, mE5 0.57, OpenAI-Embedding 0.58, SAILER 0.62, BM25+SAILER score average 0.65, LegalSearchLM 0.68 (authors' method, **[AUTHOR]**). Stricter P@5, which needs fine-grained factor matching: BM25 0.34, SAILER 0.22, Contriever 0.01, LegalSearchLM 0.35. The authors attribute the decline in embedding methods on harder queries to information lost in vectorisation — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.225.pdf).

**aarch64 and execution notes.**
- `flash-attn` has only one file on PyPI and no aarch64 wheel, so it would need a source build. The cards recommend flash_attention_2 for Qwen3 but do not require it — [PyPI](https://pypi.org/pypi/flash-attn/json); [Qwen3 card](https://huggingface.co/Qwen/Qwen3-Embedding-4B).
- `faiss-gpu` lists no aarch64 wheel, while `faiss-cpu` 1.15.1 has manylinux aarch64 wheels — [faiss-gpu](https://pypi.org/pypi/faiss-gpu/json); [faiss-cpu](https://pypi.org/pypi/faiss-cpu/json).
- `onnxruntime-gpu` 1.31.1 and `bitsandbytes` 0.50.2 do have aarch64 wheels — [onnxruntime-gpu](https://pypi.org/pypi/onnxruntime-gpu/json); [bitsandbytes](https://pypi.org/pypi/bitsandbytes/json).
- pplx-embed loads with `trust_remote_code=True`, outputs unnormalised int8 to be compared by cosine, and takes no instruction prefix — [card](https://huggingface.co/perplexity-ai/pplx-embed-v1-4b).

### Inferences
- The 0.77-point LawIRKo spread among the top four is probably not decisive, though no confidence intervals are published. Param count should break the tie: arctic-ko and PIXIE-Rune are about 0.6B against 4B for pplx and Qwen3-4B.
- Dense retrieval beat BM25 by about 2.3x on natural-language fire-safety questions, but lost to BM25 on the bar exam with whole-judgment indexing. These are not contradictory. Whole-judgment indexing forces a long 이유 through one vector or truncates it, and LRAGE's public and criminal columns have about 40 questions each if the 2.5-point accuracy steps reflect single questions (my inference). So LRAGE should not be read as "dense is bad for Korean law"; it may equally be read as "dense on unchunked judgments is bad".
- Domain fine-tuning gave +3.48 points of Recall@10 on BGE-M3, comparable to or larger than the gaps between leading base models. If labelled pairs can be derived from 판시사항 to 이유 links, fine-tuning may be worth more than swapping models.
- Avoid jina-v5 if the assignment or any later use could count as commercial. Its scores do not justify the licence risk.
- Storage arithmetic under an **assumed** 1M chunks: 1024-d float32 is about 4.1 GB; 2560-d float32 is about 10.2 GB. Either fits in 121 GB of shared memory.

### Gaps
- No embedding evaluation over Korean court decisions with natural legal questions turned up, apart from the above bar-exam and criminal case work, and neither tests the current model set (KURE, arctic-ko, PIXIE, Qwen3, pplx).
- No throughput or latency measurements for these embedders on GB10 or any aarch64 NVIDIA system were found.
- PIXIE-Rune-v1.5 has no third-party LawIRKo score in the leaderboard as captured.
- BGE-M3's MLDR rank and the arctic-ko long-document warning come from the same author-run table. No third-party Korean long-document ranking was found.
- The leaderboard's dataset modifications are not itemised in the README, so its LawIRKo scores may not match stock MTEB runs.

## Korean BM25 (Kiwi vs Mecab vs char n-gram), learned sparse and late interaction

### Takeaway
Tokeniser differences are small and the one direct average favours Mecab (Recall@10 0.8731 vs Kiwi 0.8443), but no legal per-dataset split or char n-gram comparison was found. Learned sparse now beats BM25 by about 0.11 NDCG on general Korean benchmarks **[AUTHOR]**, and PIXIE-Splade-v1.5 is the most credible legal candidate at LawIRKo 75.72, about level with the best dense models.

### Cited Findings

**BM25 tokeniser comparison.** Average at k=10 over the benchmark's Korean retrieval tasks **[3P]**. The results are measured with the gold document included in the candidate list per its Stage 1 description, and the README states no per-dataset split — [Stage 1 README](https://raw.githubusercontent.com/jungzuna/reranker-simple-benchmark/main/eval/results/stage1/README.md).

| Tokeniser | Recall@10 | NDCG@10 |
|---|---|---|
| Mecab | 0.8731 | 0.7433 |
| Okt | 0.8655 | 0.7474 |
| Kkma | 0.8504 | 0.7358 |
| Kiwi | 0.8443 | 0.7210 |

**Other tokeniser evidence.**
- A project PR reports fused chunk Recall@10 rising from 0.747 to 0.761 after noise removal and a custom Kiwi dictionary; the corpus is not stated to be legal **[SNIPPET]** — [LittleBitAI PR #64](https://github.com/LittleBitAI/rfg_rag/pull/64). So dictionary work moved recall by a similar magnitude to the tokeniser gap above.
- A small test (410 documents, 100 queries) found that Kiwi morpheme splitting matched compound nouns less well than other settings; the numeric labels could not be attributed reliably **[SNIPPET]** — [AutoRAG PR #1935](https://github.com/Marker-Inc-Korea/AutoRAG/pull/1935).
- AutoRAG recommends Kiwi for Korean documents, but this is a recommendation and not a measurement — [AutoRAG docs](https://marker-inc-korea.github.io/AutoRAG/nodes/retrieval/bm25.html).
- "Beyond Case Law" used BM25 with Jamo decomposition as its Korean sparse baseline, reaching only Recall@10 23.39 on natural questions — [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173).

**Analogous evidence from morphologically rich legal corpora.**
- Greek statutes: pre-processing and parameter tuning matter less than query reformulation. BM25 Recall@100 went from 0.36 to 0.41 with tuning and to 0.60 with LLM reformulation. Dense Qwen3-8B reached 0.67, or 0.73 with reformulation — [GreekBarRetrieval](https://arxiv.org/pdf/2608.18752).
- Polish statutes: lemmatised BM25 did not beat raw BM25 (Hit@1 60.2 vs 61.7). Questions there always name the act, which favours lexical retrieval — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929).

**Learned sparse, ko-embedding-leaderboard [3P]** (same metric as the dense table) — [README](https://github.com/OnAnd0n/ko-embedding-leaderboard/blob/main/README.md):

| Model | LawIRKo | AutoRAG | PublicHealthQA | MIRACL-HN | Avg |
|---|---|---|---|---|---|
| telepix/PIXIE-Splade-v1.5 | 75.72 | 93.87 | 78.01 | 48.66 | 78.19 |
| yjoonjang/splade-ko-v1 | 63.62 | 94.24 | 78.69 | 54.57 | 77.00 |
| yjoonjang/inference-free-splade-ko-v1 | **95.44 (anomalous)** | 93.34 | **49.38 (anomalous)** | 53.74 | 76.75 |
| telepix/PIXIE-Splade-Preview | 48.89 | 95.95 | 79.14 | 53.18 | 74.79 |
| telepix/PIXIE-Splade-v1.0 | 51.76 | 95.97 | 77.74 | 31.36 | 70.40 |

The 95.44 and 49.38 values appear in the raw README and they do average to the stated 76.75. But they are far from every peer (LawIRKo 48.89–76.79 across both tables; PublicHealthQA 77–90), which suggests a possible column swap or evaluation artefact. Do not rely on them without re-running. The HF API also shows no licence tag for this model — [HF API](https://huggingface.co/api/models/yjoonjang/inference-free-splade-ko-v1).

**Learned sparse, cards [AUTHOR].**
- PIXIE-Splade-v1.5: MTEB(ko) NDCG@10 0.7671 vs BM25 0.6589, but RTEB(en) 0.4401 vs BM25 0.5071. Max length 5,632; Apache-2.0 — [card](https://huggingface.co/telepix/PIXIE-Splade-v1.5).
- splade-ko-v1: NDCG@10 0.7376, Recall@10 0.8391, averaging 110.77 active query dims and 783.70 corpus dims, 8,192 max length, 50,000-dim output, Apache-2.0. On the same card KURE-v1 is 0.7395 and BGE-M3 0.7339 — [card](https://huggingface.co/yjoonjang/splade-ko-v1).

**Late interaction [AUTHOR].**
- dragonkue/colbert-ko-0.1b (149M, 128-d with Matryoshka down to 32, 2048-token documents, Apache-2.0): AutoRAG 0.970, Ko-StrategyQA 0.735, NanoBEIR-Ko 0.503, average 0.737. BGE-M3-MultiVec is 0.844, 0.797, 0.569, also averaging 0.737. Competitor scores come from prior reports and may not match the same stack. Dimension reduction costs within about 0.01 — [card](https://huggingface.co/dragonkue/colbert-ko-0.1b).
- yjoonjang/colbert-ko-v1 (128-d, 1024-token documents, Apache-2.0): average NDCG@10 0.7172 vs jina-colbert-v2 0.6671 across five Korean datasets — [card](https://huggingface.co/yjoonjang/colbert-ko-v1).
- As a reranker on KBL, a ColBERT stage after BM25 was mixed and mostly unhelpful: civil 27.1 vs 28.6 for BM25 alone, public 30.0 vs 35.0, criminal 17.5 vs 12.5 — [LRAGE](https://arxiv.org/pdf/2504.01840).

**aarch64 for sparse tooling (PyPI file lists checked).**
- `kiwipiepy` 0.24.1 has manylinux aarch64 abi3 wheels for Python ≥3.9, licence Apache-2.0 per PyPI metadata — [PyPI](https://pypi.org/pypi/kiwipiepy/json).
- `mecab-ko` 1.0.3 has aarch64 wheels including cp313 — [PyPI](https://pypi.org/pypi/mecab-ko/json).
- `python-mecab-ko` 1.3.7 has aarch64 wheels only up to cp312, so it would need a source build on this machine's Python 3.13.11 — [PyPI](https://pypi.org/pypi/python-mecab-ko/json).
- `konlpy` (the usual route to Okt and Kkma) is GPL-3 and has one file with no aarch64 wheel — [PyPI](https://pypi.org/pypi/konlpy/json). It also needs a JVM, which is my understanding and was not checked in this research.
- `tantivy` has aarch64 wheels — [PyPI](https://pypi.org/pypi/tantivy/json).

### Inferences
- Choose Mecab or Kiwi by testing on the actual corpus. A 0.03 average Recall@10 gap on non-legal-dominant tasks may not carry over. Legal retrieval also depends on keeping tokens such as 제750조, 민법, and 대법원 2010다12345 intact, which no tokeniser benchmark here measured. A user dictionary and a separate exact-match field for citations look more important than tokeniser choice (design inference).
- PIXIE-Splade-v1.5's LawIRKo score suits statute lookup, but its MIRACL-HN score of 48.66 suggests weaker paraphrase handling. Treat it as a BM25 replacement candidate only after a local test against BM25.
- ColBERT at index scale is expensive: under **assumed** 1M chunks × 300 tokens × 128-d float32, raw storage is about 154 GB, above the machine's 121 GB. Using 32-d would give about 38 GB, and PLAID compression would reduce it further. Use it as a reranker over fused candidates rather than as a first stage.

### Gaps
- **No head-to-head Kiwi vs Mecab vs char n-gram BM25 measurement on Korean legal text was found.** Char n-gram had no Korean retrieval measurement at all in what I saw. A [ClickHouse issue](https://github.com/litkhai/clickhouse-hols/issues/37) plans a comparison but has no results.
- Per-dataset tokeniser scores, including LawIRKo, are not in the Stage 1 README.
- No third-party Korean evaluation of **BGE-M3's sparse head** was found. The leaderboard does not list it.
- No BM25 baseline appears in the ko-embedding-leaderboard table.
- The ColBERT Korean models have no LawIRKo or court-decision evaluation.

## Korean-capable rerankers: measured gain and cost

### Takeaway
On LawIRKo with gold-injected BM25 top-50, Qwen3-Reranker-8B leads at 0.9013, while `KURE-Reranker-base` (0.8768) ties Qwen3-4B at 2.3x the speed and `KURE-Reranker-nano` (0.8368, 386 pairs/s) beats `bge-reranker-v2-m3` (0.7906) on both quality and speed. Older Korean fine-tunes of BGE score below base BGE on this benchmark.

### Cited Findings

**reranker-simple-benchmark, 9 Korean tasks, 12,054 queries.** Gold-injected BM25 top-50, max_length 8192 or model maximum, RTX A6000 with bf16 and flash_attention_2 (sdpa for KaLM). PPS is forward pass only, at the fastest batch size. The repo's relationship to KURE's authors is not stated, and the KURE card reports the same numbers, so treat KURE's rows as potentially **[AUTHOR]** — [repo](https://github.com/jungzuna/reranker-simple-benchmark); [KURE card](https://huggingface.co/nlpai-lab/KURE-Reranker-base).

| Model | Params | Mean NDCG@10 | LawIRKo | MLDR | Mean PPS | LawIRKo PPS | MLDR PPS |
|---|---|---|---|---|---|---|---|
| Qwen3-Reranker-8B | 8.2B | 0.8990 | 0.9013 | 0.8255 | 15.0 | 12.4 | 0.7 |
| Qwen3-Reranker-4B | 4.0B | 0.8916 | 0.8766 | 0.8161 | 24.3 | 19.9 | 1.1 |
| KaLM-Reranker-V1-Large-R2 | 7.5B | 0.8910 | 0.8824 | 0.7970 | 25.3 | 21.4 | 0.8 |
| KURE-Reranker-base | 1.7B | 0.8908 | 0.8768 | 0.8189 | 56.2 | 46.2 | 2.5 |
| KURE-Reranker-nano | 149M | 0.8757 | 0.8368 | 0.7966 | 482.4 | 386.0 | 16.5 |
| mxbai-rerank-large-v2 | 1.5B | 0.8607 | 0.8130 | 0.6787 | 64.8 | 54.7 | 3.2 |
| Qwen3-Reranker-0.6B | 596M | 0.8528 | 0.7865 | 0.7819 | 101.0 | 83.6 | 4.3 |
| bge-reranker-v2-m3 | 568M | 0.8518 | 0.7906 | 0.6690 | 412.6 | 345.5 | 9.3 |
| dragonkue/bge-reranker-v2-m3-ko | 568M | 0.8199 | 0.6721 | 0.7061 | 409.1 | 342.7 | 9.2 |
| upskyy/ko-reranker-8k | 568M | 0.8054 | 0.7770 | 0.5975 | 409.8 | 342.8 | 9.2 |
| Dongjin-kr/ko-reranker | 560M | 0.7861 | 0.7343 | 0.3721 | 488.0 | 381.2 | 272.7 |

Dongjin-kr's high MLDR PPS with low MLDR quality may reflect a shorter effective input length; the source does not say.

**Conflict on Korean fine-tunes.** On a financial AutoRAG benchmark, dragonkue/bge-reranker-v2-m3-ko beat base BGE at top-1 0.9123 vs 0.8772 **[AUTHOR]** — [card](https://huggingface.co/dragonkue/bge-reranker-v2-m3-ko). In the 9-task benchmark it trails base BGE, including 0.6721 vs 0.7906 on LawIRKo — [repo](https://github.com/jungzuna/reranker-simple-benchmark).

**Licences.** KURE-Reranker-base and nano are Apache-2.0, as are Qwen3-Reranker-4B and bge-reranker-v2-m3 — [KURE-base card](https://huggingface.co/nlpai-lab/KURE-Reranker-base); [HF API nano](https://huggingface.co/api/models/nlpai-lab/KURE-Reranker-nano); [HF API Qwen3-4B](https://huggingface.co/api/models/Qwen/Qwen3-Reranker-4B); [HF API BGE](https://huggingface.co/api/models/BAAI/bge-reranker-v2-m3). KURE-Reranker-base scores via "yes"/"no" logits on a Qwen3-1.7B causal LM, 8,192 max input — [card](https://huggingface.co/nlpai-lab/KURE-Reranker-base).

**Effect on Korean bar exam answers (LRAGE) [3P].** BM25 over KoPS with Llama-3.1-8B, top-3. BM25 alone: civil 28.6, public 35.0, criminal 12.5. BM25 + cross-encoder: 31.4, 40.0, 17.5. BM25 + T5: 31.4, 35.0, 15.0. The authors note effectiveness varies by task and corpus — [arXiv 2504.01840](https://arxiv.org/pdf/2504.01840).

**LLM reranking.**
- Polish statutes (82,508 articles, 264 retrievable bar and counsel questions, single-author preprint): removing the LLM reranker cost 27.6 points of Hit@1. The reranker is hosted gemini-3.1-flash-lite, so that exact stage is not allowed under this project's constraints, but the effect size is relevant. Its advantage held at k=1 and k=5 and was gone by k=10. A no-LLM pipeline (BM25 × 2 + dense, weighted RRF, deterministic prior) matched or beat it at k≥20 (86.0 vs 84.5) at about one ninth the latency — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929).
- That paper also summarises Dadas and Grębowiec (2024): most rerankers generalise poorly for Polish and underperform a strong dense retriever, except large models — same source.

**General contradicting evidence.** A general-purpose Cohere reranker reduced legal performance on LegalBench-RAG, 24.34% vs 26.30% at Recall@8, per StrucChunk's citation of prior work — [arXiv 2610.26313](https://arxiv.org/html/2610.26313). Anthropic's vendor evaluation reports reranking moved failure rate from 2.9% to 1.9% (top 150 to top 20) — [Anthropic](https://www.anthropic.com/engineering/contextual-retrieval).

**aarch64.** I found no report specific to these rerankers on aarch64. The published PPS numbers use flash_attention_2, which lacks a prebuilt aarch64 wheel — [PyPI](https://pypi.org/pypi/flash-attn/json). So GB10 runs will likely use sdpa.

### Inferences
Latency arithmetic from the table above. It assumes RTX A6000 throughput, which GB10 will not necessarily match:

| Model | 50 pairs at LawIRKo PPS (article-length) | 50 pairs at MLDR PPS (long-document) |
|---|---|---|
| Qwen3-Reranker-8B | 4.0 s | 71 s |
| Qwen3-Reranker-4B | 2.5 s | 45 s |
| KURE-Reranker-base | 1.1 s | 20 s |
| KURE-Reranker-nano | 0.13 s | 3.0 s |
| bge-reranker-v2-m3 | 0.14 s | 5.4 s |

- Reranker cost scales badly with text length, so rerank chunks and not whole 이유. A 2-stage cascade is plausible: nano over 100–200 candidates, then KURE-base or Qwen3-4B over the top 20–30.
- `KURE-Reranker-nano` looks like the best default and `KURE-Reranker-base` the best quality-per-cost option. Validate both on local labels, since a single fine-tune moved LawIRKo by 0.12 (BGE 0.7906 vs its dragonkue Korean fine-tune 0.6721).
- A local LLM reranker is worth testing only for the top ~10–20 and only if head precision matters. The bar-exam context window is the deciding factor.

### Gaps
- **Gold injection inflates absolute NDCG and means these tables do not measure gain over a real first stage.** No Korean legal study gives before/after reranker NDCG from a real hybrid candidate list.
- No Korean-language evaluation of LLM rerankers with a local model was found.
- No Korean reranker benchmark uses court decisions or bar-exam questions as queries.
- No GB10 or aarch64 reranker throughput was found.
- LRAGE's cross-encoder rerank uses an unspecified default model in the table I read, and sample sizes are small.

## Legal chunking evidence

### Takeaway
Structure-aware (article or section) chunking has the strongest measured advantage over fixed-size chunking for statutes, with HR@5 0.594 → 0.861 on Thai financial law. For decisions, no Korean test of headnote-first exists, and the closest evidence favours LLM document-summary prefixes at one call per document, which is far cheaper locally than per-chunk contextual retrieval. Ferraris et al. (2024) is often cited, but it reports no numbers in the abstract I could read and did not test article-level chunking.

### Cited Findings

**Ferraris et al. (JURIX 2024).** Compared simple text splitting, recursive regex splitting, and semantic chunking on the GDPR with 17 questions by cosine similarity. "None of the methods consistently produced high semantic relevance on an individual chunk level." The abstract page shows no numeric scores — [IOS Press](https://ebooks.iospress.nl/doi/10.3233/FAIA241255). Article-level chunking was not one of the three methods. A claim attributing an article-level advantage to this paper should be rejected unless the full text shows it.

**Article or section vs fixed-size.**

| Corpus | Fixed-size or best baseline | Structure-aware | Source |
|---|---|---|---|
| NitiBench-CCL Thai financial law, 3,730 queries, dense | Naive 553-char: HR@5 0.594, MRR@5 0.498, HR@10 0.633 | Section-aware: 0.861, 0.735, 0.903. StrucChunk: 0.856, 0.736, 0.909 | [StrucChunk](https://arxiv.org/html/2610.26313) |
| GDPR, 501 queries | Best baseline R@5 0.818, nDCG@10 0.767 | StrucChunk 0.908, 0.964 | same |
| Indian CrPC, 501 queries | Best baseline R@5 0.557, nDCG@10 0.508 | StrucChunk 0.804, 0.788 | same |
| Indian CPC, 501 queries | Best baseline R@5 0.158, nDCG@10 0.149 | StrucChunk 0.259, 0.245 | same |

The StrucChunk rows are **[AUTHOR]**, from an independent-researcher preprint with a single annotator for CrPC, CPC and GDPR, an unfilled agreement figure ("X/100"), and a query count inconsistency. The authors state it is untested on case law. The Thai section-aware baseline is the third-party comparison point. Boundary precision was 7.7% for recursive vs 100%, and cross-reference preservation 0% vs 97.6%, on CrPC — [same source](https://arxiv.org/html/2610.26313).

A secondary summary of a 2026 Electronics paper on EU electricity regulation reports article-level best at top-10 recall (0.4190) while sliding window was best on rank-sensitive metrics **[SNIPPET]** — [DEV Community](https://dev.to/ali_82f3409ed625e8ba8515b/rag-chunking-tested-what-actually-improves-retrieval-58aj).

**Korean statute length point of reference.** The Korean statute corpus in "Beyond Case Law" averages 103 words per document, with citation links resolved into a graph because they appear as unstructured text — [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173). Polish articles average 1,334 characters with 159,434 embedded chunks for 82,508 articles — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929).

**Citation-graph expansion for statutes.** SAR adds about 1–4.6 points of Recall@10 (+4.56 with Qwen3-0.6B, +0.93 with BGE-M3) **[AUTHOR]** — [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173).

**Summary prefixes (Reuter et al. 2025, SAC).** One LLM summary per document is prepended to each chunk. On LegalBench-RAG (contracts, not statutes or cases), DRM above 95% on ContractNLI's 362-document pool with the baseline; SAC is described as halving mismatch. Summary used gpt-4o-mini; gte-large embeddings.

| Chunk chars | Summary chars | Precision % | Recall % | DRM % |
|---|---|---|---|---|
| 200 | 150 | 10.64 | 23.43 | 20.70 |
| 500 | 150 | 11.03 | 41.80 | 19.29 |
| 500 | 300 | 8.45 | 37.77 | 20.61 |
| 800 | 150 | 7.76 | 42.93 | 34.96 |
| 800 | 300 | 6.79 | 43.90 | 29.68 |

Expert-guided prompts did not improve overall on generic prompts. SAC has not been benchmarked against late chunking or RAPTOR — [arXiv 2510.06999](https://arxiv.org/html/2510.06999v1).

**Contextual retrieval.**
- Anthropic **[AUTHOR]**: failure at top-20 fell from 5.7% to 3.7% (−35%) with contextual embeddings, to 2.9% (−49%) with contextual BM25, and to 1.9% (−67%) with reranking. Context is 50–100 tokens per chunk; cost is $1.02 per million document tokens with prompt caching — [Anthropic](https://www.anthropic.com/engineering/contextual-retrieval).
- Local LLM: a study on a 24 GB RTX 4090 used Phi-3.5-mini (4-bit) at about 20 GB VRAM and could only run on a 20% subset of NFCorpus. It reports contextual rank fusion generally better than late chunking, but generation differences not notable, and BGE-M3 on NFCorpus favoured early chunking — [arXiv 2504.19754](https://www.alphaxiv.org/abs/2504.19754v1). Non-legal and not a matched comparison, since data sizes differ.

**Late chunking.** A 3.63% relative improvement (1.9% absolute) over naive chunking on sentence boundaries, with consistent gains on NFCorpus but naive chunking better on some reading-comprehension tasks with large chunks **[AUTHOR]**, from Jina — [arXiv 2409.04701](https://arxiv.org/html/2409.04701v3). No legal test was found. Long-context models needed: all those in the model table above qualify nominally, but arctic-ko was trained at 1300 tokens — [card](https://huggingface.co/dragonkue/snowflake-arctic-embed-l-v2.0-ko).

**Surrogates or derived text for statutes.** LLM summary, theme, concepts, and hypothetical-question annotations generated at index time: BM25 over surrogates alone was poor (Hit@1 45.8 vs 61.7 for raw BM25), and the value came via a cascade with raw-text fusion and LLM reranking (ASCR-H 72.3). Dense + surrogate fused 54.9 vs dense 52.3 — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929). Replacing verbatim text with surrogates is therefore a poor idea on this evidence.

**Headnote and case-summary evidence.**
- An agentic RAG study on the Korean Bar Exam uses top-10 statute articles and top-10 **case summaries** as its naive baseline, and reports case law tools associated with the largest accuracy gains **[SNIPPET]** — [ResearchGate](https://www.researchgate.net/publication/412158191_Agentic_RAG_for_Legal_Question_Answering_in_Civil_Law_Evidence_from_the_Korean_Bar_Examination).
- Error analysis for Korean criminal-procedure RAG: precedent selection was 23.7% of errors vs 0.8% for legislation application **[SNIPPET]** — [Seo & Utsuro, FEVER 2025](https://aclanthology.org/2025.fever-1.7.pdf).
- For Indian judgments, grouping sentences by rhetorical role (Fact, Ratio, Ruling) is proposed since related information is otherwise fragmented across chunks **[SNIPPET]** — [arXiv 2608.06828](https://arxiv.org/pdf/2608.06828).
- Not headnote evidence, but a useful baseline: LegalBench-RAG's fixed chunker is 500 characters with no overlap, compared against a recursive splitter **[SNIPPET]** — [arXiv 2408.10343](https://arxiv.org/pdf/2408.10343).
- CanLegalRAGBench tests case law with recursive splitting at 1024–8192 characters and 128-character overlap **[SNIPPET]** — [arXiv 2605.30497](https://arxiv.org/pdf/2605.30497).

### Inferences
Proposed design for this corpus, inferred from the above and not directly tested on it:
- **Statutes:** index at 조 level, keep 항 inside the parent, and split only over-long articles at 항 boundaries. Prefix each with law name and article heading. Add citation-link expansion if articles delegate to each other, which fits 8 statutes with internal cross-references.
- **Decisions:** index separately (a) 판시사항 and 판결요지 as a compact high-precision layer and (b) 이유 chunks split on section markers with fallback at about 500–1,000 characters. Return a parent decision block for generation, so hits on 이유 pull the relevant 요지 and citation. Parent-child is unsupported by direct measured legal evidence here, so treat it as a design choice to test.
- **Context prefix:** test SAC-like single-summary or 판결요지-as-prefix before per-chunk contextual retrieval. Decisions that have 판시사항 and 판결요지 already have a human-written summary, requiring no LLM. Only those lacking them require generation.
- Call-count arithmetic: one per document is about 49,000 calls. Per-chunk contextual retrieval under an **assumed** 1M chunks is 1M calls, about 28 hours at an assumed 10 chunks/s. With 121 GB of memory, the throughput limit is likely GPU and not memory. Measure before committing.
- Bar-exam questions are long fact patterns. Queries may match 이유 fact narratives or 판결요지 doctrine differently, and this is why both layers are worth evaluating, rather than headnote-only.

### Gaps
- **No study was found directly comparing headnote-first (판시사항/판결요지) indexing with full-text chunking on Korean decisions.** That is the largest gap in this section.
- No head-to-head of parent-child retrieval on legal text was found.
- No legal test of contextual retrieval using a local LLM, or of late chunking at all, was found. No wall-clock numbers for these on a GB10 exist.
- The full Ferraris paper and its GitHub repository were not available. The KCC civil case dataset paper returned HTTP 403 from [ACM](https://dl.acm.org/doi/10.1145/3805712.3808594), so its results are unread.

## Hybrid fusion, candidate depth, top-k, context ordering and length

### Takeaway
Do not assume hybrid helps. On Korean statutes and Greek statutes where dense was much stronger than BM25, RRF lowered results (BGE-M3 Recall@10 53.77 → 49.77; Qwen3-8B Recall@100 0.67 → 0.64), whereas it helped when BM25 was competitive (Polish Hit@100 86.7 vs dense 74.6). Retrieve about 100–150 candidates, rerank, and tune weighted fusion on local validation data, while keeping final context near 5–10 chunks for a Korean bar-exam-style generator until measured otherwise.

### Cited Findings

**Fusion measured on legal corpora.**

| Corpus | Dense alone | BM25 alone | RRF hybrid | Source |
|---|---|---|---|---|
| Korean statutes QA (BGE-M3) | R@10 53.77; R@50 72.79; nDCG@10 37.67 | 23.39; 40.63; 16.95 | 49.77; 71.82; 32.67 | [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173) |
| Korean statutes QA (Qwen3-0.6B) | R@10 48.70; R@50 69.02; nDCG@10 33.02 | as above | 45.13; 68.63; 30.05 | same |
| Greek bar statutes (Qwen3-8B, k=60) | R@100 0.67 | 0.36 | 0.64 | [arXiv 2608.18752](https://arxiv.org/pdf/2608.18752) |
| Polish bar statutes (mE5-large), Hit@1/5/10/20/50/100 | 52.3 / 68.2 / 71.6 / 72.7 / 74.6 / 74.6 | 61.7 / 73.9 / 76.1 / 79.2 / 83.0 / 84.1 | 61.7 / 75.8 / 80.3 / 83.3 / 85.6 / 86.7 | [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929) |
| LEGAR BENCH Korean cases, P@5 | SAILER 0.62 | 0.51 | score average with SAILER 0.65 | [ACL Anthology](https://aclanthology.org/2025.emnlp-main.225.pdf) |

The "Beyond Case Law" authors attribute the drop to noise from a weak auxiliary ranking signal — [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173). The Polish paper uses RRF k0=20 and retrieval depth D=100, and every one of its questions names the act — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929).

**RRF vs weighted.**
- Contract retrieval, weights averaged over seven top-k values: 100/0 dense P 11.03, R 41.80; 75/25 P 10.57, R 42.54; 50/50 P 9.54, R 41.47; 25/75 P 8.23, R 36.56. The authors kept dense only — [arXiv 2510.06999](https://arxiv.org/html/2510.06999v1).
- Non-legal, finance: RRF at 0.1892 narrowly beat an equal-weight linear blend, and linear showed a broad inverted-U peaking at α=0.5 **[SNIPPET]** — [arXiv 2608.00183](https://arxiv.org/pdf/2608.00183).
- LegalBench-RAG char Recall@8: Recursive + Dense 23.59, Naive Hybrid 18.46, BM25 10.10 **[AUTHOR]** — [StrucChunk](https://arxiv.org/html/2610.26313).
- Vendor guidance, not a measurement: RRF if score distributions differ significantly; weighted when evaluation data shows one retriever wins **[SNIPPET]** — [Spice AI](https://spice.ai/learn/reciprocal-rank-fusion).

**Depth.** Recall gain continues far past 10:
- BGE-M3 goes 53.77 → 61.66 → 72.79 for R@10/20/50 on Korean statutes — [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173).
- Polish hybrid Hit goes 80.3 @10 → 86.7 @100 — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929).
- Greek uses Recall@100 as its primary coverage metric — [arXiv 2608.18752](https://arxiv.org/pdf/2608.18752).
- Anthropic retrieves 150 and reranks to 20 **[AUTHOR]** — [Anthropic](https://www.anthropic.com/engineering/contextual-retrieval).
- The Korean reranker benchmark uses BM25 top-50 (gold injected) — [repo](https://github.com/jungzuna/reranker-simple-benchmark).

**Query reformulation competes with fusion.** Greek BM25 Recall@100 goes +0.23 with one LLM reformulation; dense goes +0.06, with a Time/q of 5.13 against 1.23 for dense alone (M3 Ultra local inference). One round of the ReAct-BM25 loop is listed at Time/q 141.9 and 54.9k tokens per query, so iterative reformulation is far costlier — [arXiv 2608.18752](https://arxiv.org/pdf/2608.18752). In Polish, by contrast, query expansion hurt BM25 (Hit@1 50.4 vs 61.7) — [arXiv 2608.30929](https://arxiv.org/pdf/2608.30929).

**Generator context, Korean.** With BGE-M3 top-5 on Korean expert QA, gains from retrieval remain well below gold context: for example Exaone3.5-7.8B zero-shot 28.64, top-5 32.65, gold 42.84, and Qwen3-8B 27.24, 32.39, 43.49 (first numeric metric in Table 9; see the paper for each metric's definition) — [arXiv 2604.06173](https://arxiv.org/pdf/2604.06173).

**Context ordering and size.**
- Cao et al. 2025 reported that averages are often stable across order and k ∈ {5, 10, 25, 50, 75, 100} — as summarised in [arXiv 2605.27105](https://arxiv.org/html/2605.27105).
- A 2026 reproduction with LLaMA-3.1:8B found measurable sensitivity that grows with k. On HotpotQA, **reverse order (best chunk last) increasingly beat standard at larger k**, and curves plateaued near 50 passages. On NQ, results were largely order-stable. Lost-in-the-middle's U-shape did not reproduce. At 500 topics, the winning order can flip across subsets, so calibrated budgets of 1,000–2,000 were used. Exact deltas are only in figures — same source.
- Reranking with E5 helped at k=5 and k=10; by k≥50 reranked curves approached BM25 levels — same source.
- Insufficient context raised Gemma's incorrect-answer rate from 10.2% to 66.1% **[SNIPPET]** — [Google Research](https://research.google/blog/deeper-insights-into-retrieval-augmented-generation-the-role-of-sufficient-context/).
- For domain-document QA, one study reports accuracy peaking at K=50, dipping at K=200, and 78.4% at K=5 **[SNIPPET]** — [alphaXiv 2604.04948](https://www.alphaxiv.org/abs/2604.04948).
- None of these are legal or Korean.

### Inferences
- Fusion outcome tracks the strength of the auxiliary signal. Korean bar questions are fact-heavy and rarely name articles, which resembles the Greek and Korean results and differs from Polish, where the act is always named. Questions citing 조 or 사건번호 are the exception, and they suggest **query routing**: exact-match lookup when a citation is present and dense-weighted retrieval otherwise. This is my inference and needs a local test.
- Start values to sweep (none are established legal defaults): 100 candidates per retriever, RRF with k ∈ {20, 60}, weighted dense/BM25 at 1.0, 0.75, 0.5, rerank to 5–10 for generation, with 20 as an upper test. Include "dense only + rerank" as a control, since the evidence says it can win.
- Evaluate with paired tests and at least several hundred queries, since small samples can flip conclusions per the reproduction above.
- Ordering: test best-last as a cheap experiment, since multi-hop legal reasoning resembles HotpotQA more than NQ. The direction is not established for Korean law.

### Gaps
- **No Korean legal evaluation of weighted fusion vs RRF was found**, and none sweeps candidate depth with a reranker in place.
- No context-order or context-length study on Korean legal questions was found. The KBL and LRAGE defaults of top-3 are conventions and not optimised values.
- The bar-exam corpus mix of statutes and decisions has no measured guidance on how to allocate context between them, other than the top-10 + top-10 baseline **[SNIPPET]** noted above.
- Fusion rows above come from different corpora, query types, and dense encoders, so they cannot be compared across rows.
