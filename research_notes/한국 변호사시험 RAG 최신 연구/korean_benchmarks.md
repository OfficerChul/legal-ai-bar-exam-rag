# Korean legal AI benchmarks and bar exam MCQ accuracy (as of 2026-10-31)

Evidence labels used below:
- **[paper]**: read in the paper's full text or PDF table.
- **[abstract]**: only the abstract was read.
- **[self-reported]**: published by the model's own developer, measured with its own harness.
- **[vendor]**: company claim relayed by the press.
- **[aggregator]**: third-party leaderboard, unverified.
- **[measured here]**: computed directly by me from released files.

## KBL, KCL, LBOX Open, KMMLU-Pro: setup, sizes, per-model accuracy, closed-book vs evidence gaps

### Takeaway
On recent Korean bar MCQs, closed-book accuracy was 18-48% in KBL's 2024-era models and 22-66% in KCL's 2025-era models. Giving question-specific gold precedents adds about 20-37 points in most KCL models, while KBL's generic BM25 over a raw corpus moved GPT-4 by only -5.8 to +8.5 points per subject. The gap between gold evidence and naive retrieval is the largest lever in this literature.

### Cited Findings

**KBL (Kim et al., EMNLP 2024 Findings) [paper]**
- Size: 7 knowledge tasks (510 examples), 4 reasoning tasks (288), bar exam in 4 domains and 53 tasks (2,510 examples) — [arXiv 2410.08731](https://arxiv.org/abs/2410.08731).
- Bar breakdown: criminal 520 and public 520 (2012-2024, 40/yr), civil 910 (2012-2024, 70/yr), professional responsibility 560 (2010-2023, 40/yr) — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- Three-subject structure is 150 questions per year. Your 2,250 = 15 x 150 extends this by the 2025 and 2026 exams (my arithmetic).
- Scoring: closed models generate a letter A-E. Open models were scored by comparing average logits over each (question, choice) pair, because their performance "tend[s] to drop significantly" when generating labels directly — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). Open and closed scores in Table 2 are therefore not strictly the same protocol.
- AVG_B is the unweighted mean of the 3 subjects (e.g. (39.2+46.7+58.3)/3 = 48.1). It is not question-weighted (my check).

2024 exam closed-book, Table 2 (%) — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf):

| Model | AVG_B | Criminal | Civil | Public |
|---|---|---|---|---|
| Most frequent label | 24 | 23 | 26 | 23 |
| EEVE-10.8b | 17.7 | 12.5 | 15.7 | 25.0 |
| KULLM3-10.7b | 20.0 | 20.0 | 20.0 | 20.0 |
| LG-Exaone-3.0-7.8b | 20.8 | 22.5 | 20.0 | 20.0 |
| Qwen2-7b | 28.1 | 35.0 | 24.3 | 25.0 |
| Qwen2-72b | 31.1 | 22.5 | 35.7 | 35.0 |
| GPT-3.5 | 23.1 | 15.0 | 24.3 | 30.0 |
| GPT-4o-mini | 29.6 | 25.0 | 31.4 | 32.5 |
| Claude-3-sonnet | 33.5 | 27.5 | 32.9 | 40.0 |
| Claude-3-opus | 41.0 | 27.5 | 42.9 | 52.5 |
| Claude-3.5-sonnet | 42.5 | 37.5 | 40.0 | 50.0 |
| GPT-4 | 48.1 | 39.2 | 46.7 | 58.3 |

- 2012-2023 average, Tables 7-9: GPT-4 criminal 40.4, civil 41.0, public 54.8. Claude-3-opus 34.4, 38.8, 49.2. GPT-3.5 20.8, 23.6, 27.2 — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- Label defect: Table 2 footnotes appear shifted. The "GPT-4" row is footnoted `gpt-4o-mini-2024-07-18` and the "GPT-4o-mini" row `gpt-4o-2024-0513`, and the Qwen2-7b/72b footnotes also look swapped. The exact identity of "GPT-4" cannot be confirmed from the table — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). LRAGE reports GPT-4o closed-book on the same exam as civil 44.3, public 57.5, criminal 32.5, which differs from KBL's "GPT-4" row — [LRAGE](https://arxiv.org/abs/2504.01840).

**KCL (Oh, Hwang, On; EACL 2026 short) [paper]**
- KCL-MCQA: 283 five-choice questions from the 2024 and 2025 bar exams, 1,103 supporting precedents, mean 3.9 per question, mean 552 tokens per question, mean 4,631 and max 13,833 tokens per precedent. KCL-Essay: 169 questions, 550 precedents, 2,739 rubrics — [arXiv 2512.24572](https://arxiv.org/abs/2512.24572), [ACL Anthology](https://aclanthology.org/2026.eacl-short.17).
- Selection: questions whose expert commentaries cite at least one precedent. The referenced precedents were then retrieved through a Korean legal search engine — [arXiv 2512.24572](https://arxiv.org/abs/2512.24572).
- Protocol: 3 runs, mean ± SD; random baseline 20%; models marked * had precedents truncated to fit context; Claude thinking budget 8k; OpenAI reasoning effort medium; open-weight models run on vLLM — [arXiv HTML](https://arxiv.org/html/2512.24572v2). Data and code are CC BY-NC 4.0 — [GitHub](https://github.com/lbox-kr/kcl), [HF lbox/kcl](https://huggingface.co/datasets/lbox/kcl).

KCL-MCQA, vanilla → with gold precedents (%), Table 2 — [arXiv 2512.24572](https://arxiv.org/abs/2512.24572):

| Group (avg) | Model | Vanilla → gold | Weights |
|---|---|---|---|
| Large Reasoning (51.2 → 81.7) | Gemini 2.5 Pro | 66.1±1.0 → 89.3±0.9 | closed |
| | Claude Sonnet 4.5 | 54.9±0.7 → 85.2±1.3 | closed |
| | GPT-5 | 53.9±1.1 → 84.2±0.2 | closed |
| | o3 | 50.2±1.2 → 83.4±1.8 | closed |
| | Claude Opus 4.1* | 57.2±1.0 → 83.3±0.7 | closed |
| | Claude 3.7 Sonnet | 50.4±1.0 → 82.0±0.3 | closed |
| | Claude Sonnet 4* | 45.7±2.1 → 78.6±1.6 | closed |
| | Qwen3 235B Thinking | 41.5±1.3 → 76.9±1.4 | **open** |
| | DeepSeek-R1* | 40.9±1.9 → 72.4±1.3 | **open** |
| Small Reasoning (37.5 → 70.6) | Gemini 2.5 Flash | 51.8±0.6 → 83.7±0.0 | closed |
| | GPT-5 Mini | 40.9±1.3 → 76.8±1.4 | closed |
| | o4-mini | 37.7±1.2 → 74.6±0.8 | closed |
| | Exaone 4.0 32B | 36.4±1.6 → 72.3±2.2 | **open** |
| | Qwen3 32B | 35.0±3.2 → 65.4±1.3 | **open** |
| | gpt-oss 120B | 29.2±1.6 → 64.1±1.2 | **open** |
| | HCX SEED Think 14B* | 31.3±0.8 → 57.6±0.3 | **open** |
| Large General (43.3 → 70.7) | Qwen3 235B Instruct | 40.9±1.3 → 74.2±0.8 | **open** |
| | Llama 4 Maverick | 43.3±0.4 → 72.3±1.0 | **open** |
| | GPT-4.1 | 47.9±1.0 → 72.0±0.4 | closed |
| | Kimi K2 Instruct | 39.5±1.2 → 71.6±1.4 | **open** |
| | A.X 4.0 | 49.1±0.5 → 71.3±0.4 | **open** |
| | Claude 3.5 Sonnet* | 45.1±0.3 → 70.8±0.9 | closed |
| | DeepSeek-V3 | 37.3±0.7 → 69.3±0.3 | **open** |
| | GPT-4o | 43.3±2.0 → 63.8±1.0 | closed |
| Small General (28.9 → 47.9) | GPT-4.1-mini | 29.4±0.7 → 60.5±1.2 | closed |
| | Claude 3.5 Haiku* | 28.0±1.3 → 54.5±1.4 | closed |
| | Gemma 3 27B | 35.1±0.3 → 53.6±0.4 | **open** |
| | Kanana 1.5 8B | 29.4±0.8 → 47.5±1.4 | **open** |
| | GPT-4o-mini | 29.9±1.5 → 46.4±0.9 | closed |
| | Aya Expanse 32B | 28.4±0.2 → 42.3±0.4 | **open** |
| | Phi-4-mini | 22.0±0.8 → 30.6±0.4 | **open** |

- KCL states the human passing threshold is 68.7%, citing a news report, and that many models exceed it with precedents — [arXiv 2512.24572](https://arxiv.org/abs/2512.24572).
- KCL reports no per-subject (공법/형사법/민사법) split for MCQA in the paper text I read — [arXiv HTML](https://arxiv.org/html/2512.24572v2).

**KMMLU-Pro (Hong et al., EMNLP 2025 Findings) [paper]**
- 2,822 questions across 14 Korean national professional licences, sourced from official PDFs, with OCR and human review. No contamination was found against FineWeb2 and the KMMLU train/validation sets — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924).
- Law category counts: Judicial Scrivener 198, Lawyer 150 (taken from KBL), Public Labor Attorney 239, Patent Attorney 109 — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924).
- Lawyer pass threshold used: 54.22 (900/1660 total-score cut-off). The paper treats it as a fixed threshold because the real exam is relative — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924). That cut-off comes from the full exam, including essays, so it is not an MCQ cut line.
- Prompt: Korean zero-shot CoT ("다음 문제에 대해 정답을 고르세요. ... 정답을 고르기 전에 차근차근 생각하고 추론하세요."), greedy decoding for non-reasoning models, temperature 0.6 and top-p 0.95 for reasoning models. Closed-book only — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924).

KMMLU-Pro overall vs Lawyer licence subset (%), Tables 2 and 8 — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924):

| Model | Overall | Lawyer (150 Q) | Judicial Scrivener | Licences passed |
|---|---|---|---|---|
| o1 | 78.09 | 49.33 | 54.55 | 10/14 |
| Claude 3.7 Sonnet + thinking | 77.70 | 56.00 | 50.00 | 12/14 |
| Claude 3.7 Sonnet | 74.52 | 53.33 | 55.56 | 10/14 |
| o3 | 73.60 | 41.33 | 45.96 | 9/14 |
| DeepSeek R1 (open) | 71.33 | 38.00 | 45.45 | 7/14 |
| Qwen3-235B + thinking (open) | 68.22 | 42.67 | 43.43 | 6/14 |
| Llama 4 Maverick (open) | 68.10 | 41.33 | 38.38 | 4/14 |
| QwQ 32B (open) | 63.94 | 39.33 | 35.35 | 5/14 |
| Qwen3-235B (open) | 62.12 | 39.33 | 38.38 | 4/14 |
| Qwen3-32B + thinking (open) | 61.14 | 34.67 | 33.33 | 3/14 |
| Qwen3-32B (open) | 58.86 | 35.33 | 33.33 | 3/14 |
| EXAONE Deep 32B (open) | 52.33 | 36.00 | 30.30 | 1/14 |
| EXAONE 3.5 32B (open) | 46.71 | 26.67 | 33.33 | 2/14 |

- I confirmed the Lawyer column mapping from the PDF text layer by denominators (e.g. 49.33% = 74/150, 54.55% = 108/198). The cell colouring that marks a pass was not readable from the text layer.

**LBOX Open (Hwang et al., 2022) [paper]**
- It has no bar exam or MCQ task. It provides a corpus of 147k precedents (259M tokens; 63k from the last 4 years, 96k from first- and second-instance courts), case name (11.3k) and statute (2.8k) classification, LJP-criminal (10.5k), LJP-civil (4.7k), summarization (20k), and the LCube model — [arXiv 2206.05224](https://arxiv.org/abs/2206.05224).
- Best reported scores: case name EM 82.9 (mt5-large); statute EM 89.4 (KoGPT-2-base + domain adaptation); LJP-civil Lv1 EM 69.1 (mt5-small + d.a.) against most-frequent baseline 56.6. These are small pre-LLM-era models — [arXiv 2206.05224](https://arxiv.org/abs/2206.05224).
- Its relevance here is that it is the source of KBL's precedent corpus (KBL describes 150k precedents, 320M tokens with the GPT-4o tokenizer) — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).

**Agentic RAG on the bar exam (Lim and Park, IEEE Access 2026) [abstract only]**
- 300 MCQs from the 2025-2026 Korean bar exams; five legal tools over MCP, covering statute search, article lookup, case search and full judgment text. GPT-5.1 95.33%, Claude Sonnet 4.5 92.67%, significantly above Naive RAG (McNemar p<.001). Gemini 2.5 Pro scored below its own Naive RAG baseline despite identical tool access — [DOI 10.1109/ACCESS.2026.3722717](https://doi.org/10.1109/ACCESS.2026.3722717), abstract via [OpenAlex](https://api.openalex.org/works/doi:10.1109/access.2026.3722717).
- This is the highest non-vendor number I found for full exam years, but it comes from one group and has no independent replication that I could find. See Gaps for what could not be checked.

### Inferences
- If 2024 and 2025 had 150 questions each, KCL-MCQA's 283 is about 94% of 300. Nearly all bar MCQs are therefore tied to precedent in expert commentary, which supports a precedent-heavy corpus. This assumes KCL's filter did not drop questions for other reasons.
- KCL scores are on a selected, precedent-linked subset, so they likely overstate full-exam accuracy, particularly for statute-only questions, and are not directly comparable to KBL or the 150-per-year exams.
- KMMLU's Lawyer column supports using overall KMMLU-Pro as a weak proxy at best. DeepSeek R1 scores 71 overall but 38 on Lawyer.
- By numbers alone, only Claude 3.7 + thinking clears 54.22 on Lawyer among the rows I extracted.

### Gaps
- KBL has no public per-subject results for newer open models beyond those listed above. Its evaluation dump is on [HF](https://huggingface.co/datasets/lbox/kbl-emnlp24-evaluation-results/tree/main), which I did not analyze.
- The specific exam year behind KMMLU-Pro's 150 Lawyer questions was not found in the parts I read.
- No KCL results on models newer than the paper's set were found; the repo lists no leaderboard.

## KBL's RAG: corpus, retriever, top-k, prompt, gains and failure modes

### Takeaway
KBL used plain BM25 on whole documents, querying with the question stem only. It gave GPT-4 small subject-dependent gains and hurt weaker Claude models. The released 2024 retrieval data show stem-only queries for every question, which is a likely cause of the weak gains rather than evidence that retrieval has low value.

### Cited Findings
- **Corpora:** 150k precedents (320M tokens) from LBOX Open; 220k statute articles (52M tokens) including municipal ordinances and rules, each article prefixed with its act name — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). The KBL abstract/introduction also says "11k currently active" articles while Section 3 says 220k; the paper says statutes are "as of Nov. 2023" while the repo says 220,160 articles "Dumped at Nov2024" — [KBL repo](https://github.com/lbox-kr/kbl). The dump date is unresolved.
- **Retriever:** pyserini BM25 with default settings via LuceneSearcher, no re-ranking, no dense retrieval — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). Each judgment is one document — [LRAGE](https://arxiv.org/abs/2504.01840).
- **Top-k:** paper says 1-8 documents, tuned by reducing from the context maximum until performance stops improving, with exact numbers "in the accompanying code" — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). The paper does not state per-task k in text.
- **Query:** "the question is used as a query"; only the HALL task uses (question, choice) pairs — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- **Build script:** default `top_k=20`, with a query format of `\n질문: {question}` — [2_build_rag_dataset.py](https://github.com/lbox-kr/kbl/blob/main/scripts/2_build_rag_dataset.py). The per-option branch is controlled by an inverted-looking flag (`--retrieve_with_question_only` routes to the per-answer branch).
- **[measured here] 2024 files in [lbox/kbl-rag](https://huggingface.co/datasets/lbox/kbl-rag):** 150/150 questions use stem-only retrieval in all of rag_p, rag_s and rag_ps. Stored docs per question: rag_p 5, rag_s 20, rag_ps 20 (stored count may exceed what was fed to the model). Median passage length: precedents 7,558-8,661 characters; statutes 585-686 characters.
- **[measured here] retrieval examples:** for civil Q1 ("소멸시효에 관한 설명 중 옳은 것은?"), top-1 is a 수능 세계지리 등급결정 case. Top-1 for civil Q3 (친권) and Q4 (조합계약) begin with criminal sentencing 주문. This is an anecdotal look at 4 questions, using only the opening text, and is not a recall measurement.
- **Base prompt (non-RAG):** system "당신은 사용자의 질문에 친절하고 논리적으로 답변해 주는 법률 전문가 챗봇 입니다."; user "### 질문: {question} 다음 각 선택지를 읽고 A, B, C, D, E 중 하나를 선택하여 '답변: A' 와 같이 단답식으로 답해 주세요. A. ... E. ... ### 답변:", i.e. direct answer without CoT — [lm-evaluation-harness KBL task](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/kbl). I did not read the exact RAG prompt yaml.

RAG results on 2024 bar (%), Table 2 — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf):

| Model | AVG_B | Criminal | Civil | Public |
|---|---|---|---|---|
| GPT-4 closed | 48.1 | 39.2 | 46.7 | 58.3 |
| GPT-4 + precedents | 50.9 | 41.6 | 55.2 | 55.8 |
| GPT-4 + statutes | 49.3 | 46.7 | 48.6 | 52.5 |
| GPT-4 + both | 49.7 | 46.7 | 50.0 | 52.5 |
| Claude-3-sonnet + both (closed 33.5) | 18.8 | 12.5 | 21.4 | 22.5 |
| Claude-3-opus + both (closed 41.0) | 32.1 | 32.5 | 21.4 | 42.5 |
| Claude-3.5-sonnet + both (closed 42.5) | 46.2 | 50.0 | 38.6 | 50.0 |

- **Text vs table:** the text says GPT-4 gains +7.4 in criminal and +3.3 in civil. The table gives +7.5 criminal (statutes) and +3.3 civil (both), but precedents alone give +8.5 civil — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- **Failure modes per the authors:** RAG primarily helps Rule-type questions; precedent corpus "significantly enhances" Rule-type accuracy in civil and criminal; no improvement in civil Application and only marginal in criminal Application; neither corpus helps in public; results depend on "LLM, retriever, re-ranker, corpus, etc." — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). Rule/Application accuracies are shown only in Figure 1, without published numbers in the text.

**LRAGE (same group, 2025), component sweep on the 2024 exam [paper]** — [arXiv 2504.01840](https://arxiv.org/abs/2504.01840):

| Setup (default top-3) | Civil | Public | Criminal |
|---|---|---|---|
| Llama-3.1-8B closed | 27.1 | 17.5 | 27.5 |
| BM25, Korean precedents + statutes | 28.6 | 35.0 | 12.5 |
| + ColBERT rerank | 27.1 | 30.0 | 17.5 |
| + T5 rerank | 31.4 | 35.0 | 15.0 |
| + cross-encoder rerank | 31.4 | 40.0 | 17.5 |
| mE5-L dense | 21.4 | 27.5 | 15.0 |
| bge-m3 dense | 15.7 | 27.5 | 15.0 |
| BM25, kowiki | 27.1 | 27.5 | 15.0 |
| GPT-4o closed | 44.3 | 57.5 | 32.5 |
| GPT-4o + BM25 legal corpus | 57.1 | 55.0 | 50.0 |

- The legal corpus beats kowiki; off-the-shelf dense retrievers lose to BM25 and the authors say domain adaptation is critical; reranker benefit varies by corpus and task; weak backbones degrade on criminal where GPT-4o improves — [LRAGE](https://arxiv.org/abs/2504.01840).
- KBL Knowledge tasks, Llama-3.1-8B, BM25: closed 23.9; KoPS top-3 31.0, top-5 33.5; kowiki top-3 15.1, top-5 14.5 — [LRAGE](https://arxiv.org/abs/2504.01840).
- Context order matters in English legal data: moving retrieved documents ahead of instructions raised GPT-4o-mini on LegalBench-Tiny from 58.9 to 71.4 (Wikipedia) and 55.6 to 73.1 (Pile-of-Law-mini) — [LRAGE](https://arxiv.org/abs/2504.01840).
- KCL's own description: KBL-style RAG with public corpora "not directly connected to the task yielded only negligible performance gains" — [arXiv 2512.24572](https://arxiv.org/abs/2512.24572).

### Inferences
- Stem-only querying is especially weak for this exam. Many stems are generic ("다음 설명 중 옳은 것은?") while the law sits in the options, so option-level or stem + option queries are the first thing to test. This is my reasoning from the released data, not a published result.
- Whole-judgment indexing plus truncation risks losing the relevant 법리 passage: the median retrieved precedent is about 8k characters. Your Supreme Court corpus may benefit from indexing 판시사항/판결요지 and the reasoning separately, but I found no Korean bar study testing this directly.
- GPT-4o gains +9.6 on the 3-subject mean in LRAGE (44.4 → 54.0, my arithmetic), while KBL's "GPT-4" gains +1 to +3. Both are small-sample (150 questions; roughly ±8 points at 95% for a single run), so single-exam RAG deltas in these papers should not be over-read.

### Gaps
- Per-task top-k used for KBL's reported scores was not confirmed. The README says the harness and yaml are released, but I did not confirm the value from them.
- No retrieval recall number exists in KBL or LRAGE. KCL notes its gold precedents could serve as retrieval references, but I found no published recall@k on them.

## Open-weight accuracy on these or close Korean legal tests (newest available)

### Takeaway
The only peer-reviewed bar-exam-derived open-weight numbers are KCL's: 29-49% vanilla for serious models, and up to 76.9% with gold precedents. Newer 2026 open models have only self-reported KMMLU-Pro and KBL aggregate scores, with no bar-only breakdown, and the closed-book leaders by those numbers are Solar Open 2 and DeepSeek-V4-Flash.

### Cited Findings

Bar-derived, peer-reviewed: see the KCL table above. Top open-weight with gold precedents: Qwen3 235B Thinking 76.9, Qwen3 235B Instruct 74.2, DeepSeek-R1 72.4, Llama 4 Maverick 72.3, Exaone 4.0 32B 72.3, Kimi K2 71.6, A.X 4.0 71.3 — [KCL](https://arxiv.org/abs/2512.24572). Top open-weight vanilla: A.X 4.0 49.1, Llama 4 Maverick 43.3, Qwen3 235B Thinking 41.5 — [KCL](https://arxiv.org/abs/2512.24572).

KBL aggregate and KMMLU-Pro, newer models **[self-reported, closed-book]**:

| Model | KBL* | KMMLU-Pro | Source |
|---|---|---|---|
| Solar Open 2 (250B-A15B) | 75.5 | 78.4 | [Solar Open 2](https://arxiv.org/abs/2607.20062) |
| DeepSeek-V4-Flash (284B-A13B, max) | 72.8 | 78.9 | [Solar Open 2](https://arxiv.org/abs/2607.20062) |
| MiMo-V2.5 (310B-A15B) | 69.8 | 69.1 | [Solar Open 2](https://arxiv.org/abs/2607.20062) |
| Solar Open 1 (102B-A12B) | 65.5 | 64.0 | [Solar Open 2](https://arxiv.org/abs/2607.20062), [Solar Open](https://arxiv.org/abs/2601.07022) |
| gpt-oss-120b high / medium | 62.8 / 60.1 | 62.6 / 60.5 | [Solar Open](https://arxiv.org/abs/2601.07022) |
| GLM-4.5-Air (110B) | 60.6 | 60.7 | [Solar Open](https://arxiv.org/abs/2601.07022) |
| GPT-5.4 mini (closed, reference) | 75.3 | 78.1 | [Solar Open 2](https://arxiv.org/abs/2607.20062) |
| Claude Haiku 4.5 (closed, reference) | 69.9 | 67.9 | [Solar Open 2](https://arxiv.org/abs/2607.20062) |

\* Neither Solar report's benchmark section that I read specifies which KBL subset the single number covers. It should not be read as bar exam accuracy. KBL also includes easy knowledge and reasoning tasks, e.g. GPT-4 scored AVG_K 72 vs bar 48.1 — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). Solar Open 2 states all numbers come from its "internal evaluation harness" — [Solar Open 2](https://arxiv.org/abs/2607.20062).

KMMLU-Pro, LG reports **[self-reported, reasoning / non-reasoning]**:
- K-EXAONE (236B-A23B) 67.3 / 63.5; EXAONE 4.0 32B 67.7 / 60.0; Qwen3-235B Thinking-2507 71.6, Instruct-2507 70.9; DeepSeek-V3.2 72.1 / 70.8; gpt-oss-120b high 62.4 — [K-EXAONE report](https://arxiv.org/abs/2601.01739), [model card](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B). EXAONE 4.0's own report also gives 67.7 / 60.0 — [EXAONE 4.0](https://arxiv.org/abs/2507.11407).
- Scores for nominally similar models differ between reports, e.g. gpt-oss-120b high at 62.6 (Solar) vs 62.4 (LG), and Qwen3-235B with thinking at 68.22 (Hong et al.) vs 71.6 for the later Thinking-2507 (LG). My reading is that gaps of 1-3 points across reports are not meaningful, given differing harnesses and versions.

KMMLU-Pro, independent paper (Hong et al.) for open models: DeepSeek R1 71.33, Qwen3-235B + thinking 68.22, Llama 4 Maverick 68.10, QwQ 63.94, DeepSeek V3 60.77, Llama 4 Scout 58.14, Command A 57.48, Llama 3.3 70B 53.24, Gemma 3 27B 51.03, Mistral Small 3.1 49.49, EXAONE 3.5 32B 46.71, Gemma 3 12B 45.82 — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924).

Closed-book, 2024 bar, other small open models: Gemma-3-4b civil 37.1, public 22.5, criminal 25.0; Gemma-3-12b 28.6, 35.0, 42.5; Llama-3.1-8B 27.1, 17.5, 27.5 — [LRAGE](https://arxiv.org/abs/2504.01840). The LRAGE text calls this Table 7 result the "2025" exam while the caption says 2024.

Aggregator data **[unverified]**: A.X K1 60.3 and K-EXAONE non-reasoning 63.5 on KMMLU-Pro (WizWand, seen only via search summary; [WizWand page](https://www.wizwand.com/sota/knowledge-on-kmmlu-pro)). A "K-EXAONE 2.0" at 69.1 is listed at [BenchLM](https://benchlm.ai/models/k-exaone-2-0) with no primary source that I could confirm. Do not use these as evidence.

### Inferences
- For your constraint (open weights, no training), the best-supported model shortlist is reasoning models at 200B+ with strong Korean performance: Solar Open 2, DeepSeek-V4-Flash or V3.2, Qwen3 235B Thinking, with Exaone 4.0 32B as a compact option given its KCL gold score of 72.3 at only 32B. Whether Solar Open 2 keeps its lead on bar questions with evidence is untested.
- A realistic ceiling estimate for an open-weight pipeline on recent exams: about 72-77% if retrieval matches KCL's gold precedents using mid-2025 models, possibly more with 2026 models, and about 40-50% closed-book. These are extrapolations and not measured on your 2,250.
- Gold evidence compresses size differences partly but not fully: KCL's small models with no reasoning remain near 48 even with gold, so model tier remains a real constraint.

### Gaps
- **No published bar-only result for:** Solar Open 1/2, K-EXAONE, A.X K1, DeepSeek V3.2/V4, GLM, MiMo, or HCX newer than SEED Think 14B.
- **No primary KMMLU-Pro number found for:** HyperCLOVA X SEED, A.X K1.
- **No open-weight agentic or real-retriever result** on full exam years was found; LRAGE only used Llama-3.1-8B, which is outdated.

## Commercial Korean claims (SuperLawyer, LBOX) and their reliability

### Takeaway
Only SuperLawyer has a public score series (53.3% → 74% → 82%). All figures are company-reported on a single 150-question exam with no published method, and the percentile and cut-line framing is inconsistent. LBOX has published benchmarks and research instead of a product score that I could find.

### Cited Findings
- **2023 (BigCase GPT, 12th exam) [vendor]:** 80/150 = 53.3%; GPT-3.5 28.7%, GPT-4 34%. The article's headline says 56.8%, which is not supported by its body and cannot be produced from 150 whole questions — [유니콘팩토리 2023](https://www.unicornfactory.co.kr/article/2023101810384924087).
- **March 2025 (SuperLawyer, 14th exam) [vendor]:** 111/150 = 74%; GPT-4.5 49.3%, Claude 3.7 Sonnet 45.3% — [유니콘팩토리 2025-03](https://www.unicornfactory.co.kr/article/2025031217484678871). Comparisons were made by inputting the same questions. One press report, seen only through a search summary and not identified or opened, describes uploading the 150 questions one at a time.
- **July 2025 (SuperLawyer, same 14th exam) [vendor]:** 123/150 = 82%, "상위 5%"; Gemini 2.5 Pro 88/150 (= 58.7%, my arithmetic); cut line given as 96. No method, percentile source, or third-party verification is given — [유니콘팩토리 2025-07](https://www.unicornfactory.co.kr/article/2025070110213648305).
- **Stack [vendor]:** multi-LLM service on Claude, Gemini and ChatGPT, RAG, plus a final "팩트체커" that checks answers against trusted data — [유니콘팩토리 2025-03](https://www.unicornfactory.co.kr/article/2025031217484678871). Exclusive use of about 600 박영사 law books was seen only in a search summary of the press coverage, so the source article is unconfirmed.
- **Conflicting cut lines:** March press uses a 5-year average of 103 questions; July press uses 96 for that year — [유니콘팩토리 2025-07](https://www.unicornfactory.co.kr/article/2025070110213648305). KCL's 68.7% threshold equals 103/150 (my arithmetic), citing a news report — [KCL](https://arxiv.org/abs/2512.24572).
- **"First among non-English-speaking countries"** is the framing in press coverage of the company's announcement — [아주경제](https://www.ajunews.com/view/20250312101325151) (headline only). No source independent of the company was found.
- **LBOX:** no LBOX AI bar exam score found in my searches; I found only marketing such as free access for 15th-exam passers — [dhnews](https://www.dhnews.co.kr/news/view/1065590581495696) (search summary only). LBOX staff co-authored KBL's data origin (LBOX Open) and KCL, with repositories under `lbox-kr` — [KCL GitHub](https://github.com/lbox-kr/kcl), [LBOX Open](https://arxiv.org/abs/2206.05224).
- **No 15th-exam vendor score** was found. The MoJ published final answers in February 2026 — [법무부](https://www.moj.go.kr/bbs/moj/151/603464/artclView.do).

### Inferences
- **Magnitude is plausible, details unverifiable.** Vendor-tested Gemini 2.5 Pro at 58.7% and Claude 3.7 at 45.3% are in the same range as KCL vanilla at 66.1 and 50.4 on a different question set. A commercial RAG at 74-82% also sits below KCL's top gold score of 89.3 and the Agentic RAG result of 92-95%.
- **Why they are not reliable as benchmarks:** one exam, n=150 (95% CI about ±6 at 82%); retest on an already published exam after system changes with answers public, so tuning cannot be excluded; closed corpus including textbooks not available to you; no subject split; no method; no third-party audit.
- Textbook data may be a source of value not available in your corpus, which is case law and statutes only.

### Gaps
- Per-subject SuperLawyer results, runs per question, model routing, and whether answers were hand-fed by staff are all not public.
- Press coverage contains no independent verification that I found. The [법률신문 article](https://www.lawtimes.co.kr/news/206345) returned a redirect and I did not retry it, so it is unread.

## Hardest question types and error causes per the authors

### Takeaway
Authors point to Application-type questions, Korea-specific law knowledge, recall of specific legal text, retrieval or corpus mismatch, and model behaviour with tools. None publishes a detailed per-question-type bar error taxonomy, so most fine-grained claims remain inference.

### Cited Findings
- **Rule vs Application (KBL):** 2024 exam: civil 29 Rule, 41 Application; criminal 4 Rule, 36 Application; public 23 Rule, 17 Application — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). That is 94/150 Application (my sum). Criminal is 90% Application and is the lowest-scoring subject for every top closed model in Table 2.
- **Retrieval does not fix Application** in KBL: no gain in civil Application, marginal in criminal Application — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- **Specific-recall failure (KBL):** in the STAT task (match statute content to number) all models score 23.0-49.0, which the authors read as unreliable recall of specific legal knowledge. They note GPT-4 passed the US bar but performs low in Korea — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- **Open-model weakness (KBL):** the authors suggest strong open Korean LLMs adapted from English-dedicated bases may limit performance, and that corpus details are often undisclosed — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf).
- **Region-specific law (KMMLU):** most models fail Law and Tax & Accounting licences; none passes Judicial Scrivener or Public Accountant; o3-mini, Qwen3-235B and Llama 4 Maverick score over 85% on Pharmacist yet fail on the law-subject threshold. The authors attribute this to difficulty in "region-specific domain knowledge, particularly in legal subjects governed by Korean law" — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924). Translated MMMLU understates this gap for law — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924).
- **Knowledge vs reasoning (KCL):** vanilla performance tracks model size, attributed to memorization. Reasoning-specialized models outperform general counterparts, and Korean-tuned models (Exaone 4.0, A.X 4.0) have better knowledge coverage but smaller evidence benefit, which the authors attribute to weaker reasoning — [KCL](https://arxiv.org/abs/2512.24572).
- **KCL limits:** the gold setting assumes perfect retrieval and does not model noise, omissions or misranking — [KCL](https://arxiv.org/abs/2512.24572). So its 89.3 is a retrieval-perfect result, and there is no MCQA error analysis — [arXiv HTML](https://arxiv.org/html/2512.24572v2).
- **Tool behaviour (Agentic RAG):** three patterns: Intensive Tool Use (GPT), Efficient Utilization (Claude, gaining from extended thinking rather than added retrieval) and Tool Aversion (Gemini). Ablation shows case-law tools yield the largest gains, then statutes, then full judgment text — [DOI](https://doi.org/10.1109/ACCESS.2026.3722717).
- **Korean criminal-law RAG (Seo and Utsuro, FEVER 2025; not bar MCQ, 227 test items, generated legal opinions):** best accuracy 61.7% (140/227) with few-shot without self-query; 51.9% of errors span multiple criteria, 23.7% precedent-only, 0.8% statute-only — [ACL Anthology](https://aclanthology.org/2025.fever-1.7). This supports precedent selection as the main bottleneck, in a different task.
- **Prompt effects (KMMLU):** some reasoning models perform worse with a Korean prompt; Llama 4 shows the largest drop and did not follow the prompt's answer format. For those models, the reported score is the better of the Korean and English prompts — [arXiv 2507.08924](https://arxiv.org/abs/2507.08924). Check this for your open model.
- **Data quality (KBL):** free legal data had errors up to 21% in their tasks; 16 of 75 collected examples were corrected after lawyer review, and those were used in the HALL and MSTKE tasks — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). This concerns web-sourced items, not official bar exam answers.

### Inferences
- **Audit 2018 before trusting per-year numbers.** KBL's per-year tables show 2018 near chance for all top models: GPT-4 25.0, 20.0, 17.5; Claude-3-opus 12.5, 22.9, 22.5 — [KBL PDF](https://aclanthology.org/2024.findings-emnlp.319.pdf). Neighbouring years reach 40-65. The authors do not comment. This could indicate a data or label problem in that year rather than difficulty; check your 2018 labels against MoJ answers.
- **Old exams may not inflate results much.** GPT-4's 2012-2023 averages (40.4, 41.0, 54.8) are about the same as 2024 (39.2, 46.7, 58.3), which gives no sign of strong memorization. This does not rule out contamination for newer models.
- **Time mismatch is a likely error source in your setup:** older exams were answered under older law, whereas current statutes may differ. I found no benchmark paper that handles this explicitly, so version-aware statute retrieval and flagging older questions are worth testing.
- **Corpus coverage:** your corpus (41,940 대법원 + 7,239 헌재 + 8 statutes) is narrower but more focused than KBL's (150k precedents, of which LBOX Open reports 96k from first- and second-instance courts; 220k statute articles and ordinances). The Agentic RAG ablation and KCL imply high-court case law is the highest-value resource; public law's lack of gain in KBL may reflect its corpus having too little 헌재 material, but this is unverified.

### Gaps
- **No published per-format accuracy** was found for 옳은 것/옳지 않은 것, 조합형 (ㄱㄴㄷ), 사례형, or 박스형 on Korean bar MCQs. Press commentary on the 15th exam mentions expanded 조합형 in civil law, but I did not open that source and it is not a study.
- **Agentic RAG full text was not accessible:** IEEE Xplore and ResearchGate blocked retrieval, so its retriever and corpus details, per-subject (including whether it covers all subjects), closed-book and Naive RAG baselines, open-weight results and leakage controls are unconfirmed. A search snippet showed 48.67%, 82.00%, 95.33%, 95.33% in a garbled ablation table; I could not map these to configurations, so they should not be cited. Priority: fetch this paper manually.
