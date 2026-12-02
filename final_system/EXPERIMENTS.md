# 실험 가이드

이 시스템에서 ablation을 돌리거나 구성 요소(임베딩 모델, 리랭커, 프롬프트, 코퍼스)를 바꿔 볼 때 참고할 문서. 명령은 모두 `final_system/` 폴더에서 실행함.

**용어.** 이 문서와 코드에서 쓰는 말의 뜻.

- 발문: 문제가 묻는 문장. 예: "…에 관한 설명 중 옳지 않은 것은?"
- 지문: 사례(甲·乙 이야기)처럼 발문 아래 주어지는 본문
- 보기: 조합형 문항의 ㄱ, ㄴ, ㄷ …
- 선지: 답으로 고르는 ①–⑤
- 보기·선지: ○/×를 판단하는 문장 하나하나. 조합형 문항은 보기(ㄱ–ㅁ), 일반형 문항은 선지(①–⑤)가 여기에 해당
- 문제 전체 글: 발문, 지문, 보기, 선지를 모두 포함한 문항 원문
- 코드와 프롬프트에서는 보기·선지를 '지문'(`items`)이라고 부르고, 답 번호 ①–⑤를 `choices`로 부름(`agent.parse`). 프롬프트 문구는 바꾸면 결과가 달라질 수 있어 그대로 둠. 문항을 보기·선지로 나누는 함수는 `retrieve.option_items`

## 1. 실행 한 번이 하는 일

`python src/run.py <옵션>`을 한 번 실행하면 450문항을 아래 순서로 처리함.

1. **검색어 만들기** (`pipeline.queries_for`). 한 문항에서 최대 세 종류의 검색어를 만듦.
   - 문제 전체 글: 항상 사용
   - 쿼리 확장문: `--expand`를 켜면 사용. 모델이 미리 정리해 둔 보기·선지별 쟁점·법리 글
   - 보기·선지 하나하나(일반형은 ①–⑤ 선지, 조합형은 ㄱ–ㅁ): `--per-option`을 켜면 사용. 지문(사례 부분)은 보기·선지 검색어에 들어가지 않음
2. **검색** (`retrieve.py`의 BM25, `dense.py`의 임베딩 검색). 검색어마다, 검색기마다 상위 `--cand`개(기본 50)를 뽑음.
3. **순위 합치기** (`pipeline.rrf`). 검색기가 둘 이상이면 RRF로 순위를 합침. 양쪽 모두에서 순위가 높은 문서가 위로 올라감.
4. **다시 정렬** (`rerank.py`, 선택). 리랭커 옵션을 주면 합친 순위를 리랭커 점수로 다시 정렬함.
5. **자르고 모으기.** 검색어마다 상위 몇 개만 남기고, 모든 검색어의 결과를 합침(중복 제거).
   - 문제 전체 글과 확장문: 각각 상위 `--k`개
   - 보기·선지: 보기·선지마다 상위 `--k-option`개
   - 예: `--k 10 --k-option 4 --per-option --expand`이고 보기·선지가 5개면 10 + 10 + 4 × 5 = 최대 40개. 중복을 빼면 보통 24개 안팎이 남음.
   - 문서마다 어느 검색어로 찾았는지 표시해 둠(프롬프트에서 자료마다 "검색 출처: ③"처럼 보여 줌).
6. **자료 고르기** (`llm.select_docs`, `--select N`일 때만). 모델이 후보 중 필요한 자료를 최대 N개 고름.
7. **답변** (`llm.ask`). `--prompt`로 정한 프롬프트로 풀게 하고, 답변 마지막 줄의 "정답: N"을 읽어 채점함.
8. **저장.** `outputs/<실행 이름>.jsonl`에 문항별로 쓴 자료, 답변 전문, 정답 여부, 비용을 저장함.

**실행 이름.** 옵션에 따라 자동으로 정해짐(`run.py`의 `auto_name`).
- 예: `--retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned` → `bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln`
- 같은 이름의 결과가 이미 있으면 실행하지 않고 건너뜀.
- 옵션은 그대로 두고 코드만 고쳐서 실험하면 이름이 같아지므로, `--name`으로 새 이름을 꼭 줘야 함.
- 중간에 끊긴 실행은 같은 명령을 다시 실행하면 `outputs/<이름>.partial.jsonl`에서 이어서 풂.

## 2. 무엇을 바꾸려면 어디를 고치나

| 바꾸려는 것 | 파일 | 함수·변수 |
| --- | --- | --- |
| 임베딩 모델 | `src/dense.py` | `MODELS` |
| 리랭커 | `src/rerank.py` | `CROSS_ENCODERS`, `QWEN3`, `VoyageReranker`, `load_reranker` |
| 검색어 구성, 순위 합치기, 리랭커 적용 방식 | `src/pipeline.py` | `queries_for`, `rrf`, `_fuse_rerank`, `retrieve` |
| 문항을 보기·선지로 나누기 (조합형이면 ㄱ–ㅁ, 아니면 ①–⑤) | `src/retrieve.py` | `option_items` |
| 보기·선지와 답 번호 구조 파싱 (답 번호마다 각 보기·선지가 ○여야 하는지 ×여야 하는지) | `src/agent.py` | `parse` |
| BM25 형태소 분석 | `src/retrieve.py` | `BM25Retriever` |
| 답변 프롬프트 | `src/llm.py` | `SYSTEM_ALIGNED`, `build_prompt_aligned`, `ask` |
| 자료 고르기 프롬프트 | `src/llm.py` | `SELECT`, `select_docs` |
| 쿼리 확장 프롬프트 | `src/llm.py` | `EXPAND` (바꾸면 `data/processed/expansions.jsonl`을 지워야 새로 만듦) |
| 코퍼스에 넣을 내용 | `src/prepare.py` | `build_court_docs`, `build_statute_docs` |
| 임베딩·리랭커에 넣는 문서 텍스트 | `src/dense.py` | `doc_text` (사건번호 + 판시사항 + 판결요지) |
| 실행 옵션, 실행 이름 | `src/run.py` | `main`, `auto_name` |
| 2–4단계 | `src/run.py --route-from`, `src/factcheck.py`, `src/revote.py` | |

## 3. `run.py` 옵션

| 옵션 | 기본값 | 뜻 |
| --- | --- | --- |
| `--retrievers` | 없음 | 쓸 검색기. 쉼표로 여러 개(`bm25` 또는 `dense.py` `MODELS`의 이름). 비우면 검색 없이 풂(B0) |
| `--k` | 5 | 문제 전체 글로 검색해 가져올 문서 수. `--expand`를 켜면 확장문으로도 같은 수만큼 가져옴 |
| `--per-option` | 끔 | 보기·선지마다 따로 검색함 |
| `--k-option` | k의 절반 | `--per-option`일 때 보기·선지 하나당 가져올 문서 수 |
| `--expand` | 끔 | 쿼리 확장문으로도 검색함. 저장된 확장문을 쓰므로 추가 비용 없음 |
| `--cand` | 50 | 검색기마다 처음에 뽑는 후보 수. RRF와 리랭커는 이 안에서 순위를 정함 |
| `--reranker`, `--rerank-pool` | 끔 | 리랭커로 다시 정렬 (4절) |
| `--item-reranker`, `--item-cand`, `--item-rerank-len` | 끔, 30, 2048 | 보기·선지 검색 결과만 리랭커로 다시 정렬 (4절) |
| `--select` | 0 | 0이 아니면 모델이 후보 중 최대 N개만 골라서 답함 |
| `--prompt` | plain | `aligned`면 보기·선지마다 "근거 인용 → 대조 → 판정" 순으로 쓰게 하는 프롬프트 |
| `--refs` | 끔 | 판례마다 참조조문(그 판례가 다룬 법 조항)을 같이 보여 줌 |
| `--source-first` | 끔 | 보기·선지와 거의 같은 문장(원문)이 있는 판례·조문을 자료 맨 앞에 넣음 |
| `--route-from <실행>` | | 2단계용. 지정한 실행에서 원문 판례·조문이 자료에 빠져 있던 문항만 다시 풀고, 나머지는 그 실행의 답을 그대로 씀 |
| `--retrieval-only` | | 모델을 부르지 않고 검색 결과만 저장함(무료) |
| `--limit` | 0 | 앞에서 N문항만 풂. 앞쪽은 2024년 공법 문항이라 동작 확인용으로만 씀 |
| `--workers` | 32 | 동시에 보내는 API 요청 수. 답을 못 읽는 문항이 늘면 줄임 |
| `--name`, `--force` | | 실행 이름 직접 지정, 같은 이름의 결과가 있어도 다시 실행 |

## 4. 자주 할 실험

### 임베딩 모델 추가

`src/dense.py`의 `MODELS`에 이름을 하나 추가함.

```python
"bge-m3-ko": {"hf": "dragonkue/BGE-m3-ko"},
"me5-large": {"hf": "intfloat/multilingual-e5-large", "query_prompt": "query: ", "doc_prompt": "passage: "},
"big-model": {"hf": "org/model-3b", "bf16": True, "batch_size": 8, "max_len": 1024},
```

- `hf`: Hugging Face 모델 id
- `query_prompt`, `doc_prompt`: 모델 카드가 검색어·문서 앞에 붙이라고 하는 문자열(없으면 생략)
- `max_len`: 입력 최대 토큰(기본 512). `bf16`: L4·A100 런타임에서 BF16으로 계산(3B 이상 모델은 T4의 FP16에서 NaN이 나서 멈춤)
- 첫 실행 때 코퍼스 5만 건을 임베딩해 `data/index/<이름>_<max_len>_<문서 수>.npy`에 저장함. T4에서 0.5B급 모델은 20–40분 걸림.
- `MODELS` 항목을 고친 뒤 다시 돌릴 때는 그 `.npy`와 `<이름>_<max_len>_queries.pkl`을 지워야 함(안 지우면 옛 임베딩을 그대로 씀).

```bash
python src/run.py --retrievers me5-large --retrieval-only --limit 5    # 임베딩·검색이 도는지만 확인 (무료)
python src/run.py --retrievers me5-large                               # 단독 검색 (README 검색기 비교와 같은 조건: 문제 전체 글, 문서 5개)
python src/run.py --retrievers bm25,me5-large                          # BM25와 함께
python src/run.py --retrievers bm25,me5-large --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned   # 1단계에서 arctic-ko 대신
python src/compare.py --dir outputs,results/ablation --base bm25+arctic-ko_k5 --years 2024,2025 \
    --runs bm25+arctic-ko_k5,me5-large_k5,bm25+me5-large_k5
```

### 리랭커 붙이기

리랭커를 적용하는 방식은 세 가지이고, 모두 `src/pipeline.py`에서 처리함.

| 옵션 | 동작 | 비고 |
| --- | --- | --- |
| `--reranker X` | 검색어마다 후보 50개(`--cand`)를 리랭커로 다시 정렬해 상위 k개 | 입력 512토큰이라 긴 판례는 뒷부분이 잘림. 보기·선지별 검색을 쓰면 문항당 검색어 7개 × 50개라 큰 모델은 매우 느림 |
| `--reranker X --rerank-pool N` | 문항당 한 번만: 검색어별 상위 문서를 모아 문제 전체 기준으로 정렬하고 N개만 남김 | 리랭커 호출이 적음 |
| `--item-reranker X --item-cand 30 --item-rerank-len 2048` | 보기·선지 검색어의 결과만 상위 30개를 다시 정렬함. 문제 전체 글·확장문 결과는 그대로 | EVE 실험에 쓴 방식. 긴 입력 가능 |

- `X`에는 `rerank.py`에 등록된 이름(`bge-v2-m3`, `bge-v2-m3-ko`, `qwen3-0.6b`, `qwen3-4b`, `rerank-3`, `rerank-3-lite`)이나 Hugging Face cross-encoder id를 씀.
- Qwen3-Reranker는 cross-encoder가 아니라 yes/no 확률을 쓰는 방식이라 반드시 등록된 이름(`qwen3-0.6b`, `qwen3-4b`)으로 지정해야 함.

```bash
python src/run.py --retrievers bm25,arctic-ko --per-option --expand --prompt aligned --reranker BAAI/bge-reranker-v2-m3
python src/run.py --retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned \
    --item-reranker qwen3-0.6b --item-rerank-len 2048
python src/run.py --retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned \
    --item-reranker ysmeta/EVE-Rerank-1.0-Legal
```

새로운 종류의 리랭커(LLM 기반 등)는 `scores(query, docs)`가 문서별 점수 목록을 돌려주는 클래스 하나만 있으면 됨. `rerank.py`에 클래스를 만들고 `load_reranker`(`--reranker`용)와 `run.py`의 `--item-reranker` 분기에서 이름으로 고르게 하면 됨. 문서 텍스트는 `dense.doc_text(d)`를 씀.

모델 호출 비용 없이 검색 품질만 먼저 보려면 `src/eval_rerank.py`를 씀(GPU 권장). 보기·선지와 거의 같은 원문 문장이 있는 보기·선지에서, 그 원문 판례가 보기·선지별 상위 4위 안에 드는 비율을 잼.

```bash
python src/eval_rerank.py --rerankers qwen3-0.6b,ysmeta/EVE-Rerank-1.0-Legal --limit 150 --cand 30 --max-len 2048 --batch 4
```

이 지표는 원문 문장이 있는 보기·선지(전체의 약 32%)만 다루고 글자가 겹치는 문서에 유리함. EVE는 이 지표를 62.0 → 90.0%로 올렸지만 정답률은 84.67 → 80.89%로 떨어졌으므로, 최종 판단은 정답률로 해야 함.

#### MongoDB 리랭커 (Voyage AI API)

`rerank-3`, `rerank-3-lite`는 MongoDB가 인수한 Voyage AI의 리랭커로, 모델을 내려받지 않고 API로 호출함. 입력이 32K 토큰이라 긴 헌재 결정요지도 잘리지 않음. 리랭커 자체는 GPU가 필요 없지만, 후보를 만드는 arctic-ko 검색에는 여전히 GPU가 있는 편이 빠름.

- **키:** 따로 발급할 필요 없이 답변 모델과 같은 `OPENROUTER_API_KEY`로 OpenRouter의 `voyageai/rerank-3`을 부름. 환경 변수 `VOYAGE_API_KEY`가 있으면 그쪽을 먼저 씀.
  - `VOYAGE_API_KEY`는 MongoDB Atlas의 AI Model APIs 메뉴에서 만듦. 모델마다 처음 2억 토큰이 무료지만, 결제 수단을 등록하지 않으면 분당 1만 토큰까지만 허용돼 후보 30개짜리 요청(약 3만 토큰)을 보낼 수 없음.
- **비용 (OpenRouter):** 100만 토큰당 $0.05(`rerank-3`) 또는 $0.02(`rerank-3-lite`). 판례 문서로 재 보니 글자당 약 0.79토큰임.
  - 1단계 한 번은 보기·선지 검색어 2,106개 × 후보 30개로, 실제로 약 5,400만 토큰이 들었음. 리랭크 비용은 `rerank-3` 약 $2.7, `rerank-3-lite` $1.09이고, 답변 모델 비용 약 $0.8이 따로 듦.
  - rerank-3에 2–4단계까지 얹으면 답변 모델 비용이 $0.91 더 듦(2단계 $0.22, 3단계 $0.17, 4단계 $0.53). 2단계의 리랭크는 1단계 점수를 다시 써서 비용이 들지 않음.
  - `eval_rerank.py --limit 150`은 약 460만 토큰이라 `rerank-3` 약 $0.23, `rerank-3-lite` 약 $0.09임.
  - 실행이 끝나면 실제로 쓴 토큰과 비용을 출력함.
- **점수 캐시:** 받은 점수는 `data/index/voyage_<이름>.jsonl`에 저장되고, 같은 (검색어, 문서) 쌍은 다시 요청하지 않음. 그래서 `eval_rerank.py`에서 받은 점수를 `run.py`가 그대로 쓰고, 중간에 끊겨도 다시 실행하면 이어서 돎.
- **병렬 요청:** `run.py`는 API 리랭커일 때 리랭크할 후보를 먼저 모은 뒤 lite는 4개씩, rerank-3은 2개씩 동시에 요청함(`RERANK_WORKERS` 환경 변수로 조정). 후보 자체는 RRF 순위로 정해지므로 결과는 하나씩 요청할 때와 같음.
- **요청 한도:** OpenRouter에서 rerank-3은 4개씩 보내면 429(요청 한도 초과)가 계속 나서 멈췄음. 그래서 429가 나면 모든 요청이 함께 쉬었다가 다시 보내고, 한 요청을 최대 40번까지 다시 보냄. 2개씩 보내도록 고친 뒤에는 1단계 전체에서 다시 보낸 횟수가 4번뿐이었음.
- **검색 지시문:** 기본으로 검색어 앞에 "변호사시험 지문의 정오를 판단하는 근거가 되는 판례나 법조문을 찾는다."를 붙임. 이름 끝에 `-noinst`를 붙이면(`rerank-3-noinst`) 지시문 없이 보기·선지만 보냄.

```bash
python src/eval_rerank.py --rerankers rerank-3,rerank-3-lite --limit 150 --cand 30   # 원문 판례 상위 4위 진입률 (답변 모델 호출 없음)
python src/run.py --retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned \
    --item-reranker rerank-3   # 1단계 + MongoDB 리랭커 → bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln
python src/compare.py --dir outputs,results/final,results/ablation --base bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln \
    --runs bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln,bm25+arctic-ko_irr-rerank3lite-30_k10-ko4_opt_exp_sel12_aln
python src/compare.py --dir outputs,results/final,results/ablation --base bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc_vote4 \
    --runs bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc_vote4
```

**결과 (2026-11-13, 결과 파일은 `results/ablation`)**

원문 판례가 보기·선지별 상위 4위 안에 드는 비율(`eval_rerank.py`, 보기·선지 150개)은 RRF 62.0%에서 `rerank-3` 84.0%, `rerank-3-lite` 80.7%로 올랐음. 하지만 정답률은 오르지 않았음. 아래 표는 `rerank-3`에 2–4단계까지 얹어 리랭커 없는 최종 시스템과 단계별로 비교한 것임(450문항).

| 단계 | 리랭커 없음 | `rerank-3` | 이김 : 짐 | p |
| --- | --- | --- | --- | --- |
| 1단계 | 84.67 | 84.00 | 32 : 35 | 0.807 |
| 2단계 | 85.33 | 84.44 | 29 : 33 | 0.704 |
| 3단계 | 86.00 | 84.44 | 26 : 33 | 0.435 |
| 4단계 (최종) | 86.44 | 85.56 | 25 : 29 | 0.683 |

- **과목별 (4단계):** 공법 85.8 → 84.2, 형사법 88.3 → 85.8, 민사법 85.7 → 86.2.
- **dev·test:** dev(2024–25년)는 87.00 → 84.33으로 떨어지고 test(2026년)는 85.33 → 88.00으로 올라 방향이 엇갈림. 모든 단계에서 차이가 같은 설정을 다시 돌릴 때의 흔들림(약 ±2%p) 안에 있음.
- **`rerank-3-lite`:** 1단계만 돌렸음. 82.22%(31 : 42, p=0.242)로 기준보다 낮고, 형사법이 85.0 → 77.5로 가장 많이 떨어짐. `rerank-3`과 직접 비교하면 32 : 24(p=0.350)로 유의한 차이가 없음.
- **결론:** EVE와 같은 양상으로, 검색 지표는 크게 오르지만 정답률은 오르지 않음. 그래서 최종 시스템에 넣지 않음.

### 답변 프롬프트 바꾸기

`llm.py`의 `SYSTEM_ALIGNED`를 직접 고치면 최종 시스템도 바뀜. 새 스타일로 추가하는 편이 안전함.

1. `llm.py`에 새 시스템 프롬프트와 프롬프트 만드는 함수를 추가하고, `ask()`의 `style` 분기에 연결
2. `run.py`의 `--prompt` 선택지와 `auto_name`의 `{"aligned": "aln"}` 매핑에 새 이름 추가
3. 1단계 명령에서 `--prompt`만 바꿔 실행

보기·선지별 답변 형식(`[①] 근거 / 대조 / 판정`)을 바꾸면 `verify.py`와 `factcheck.py`가 답변을 못 읽을 수 있음(`verify.blocks`, `check_item`).

### 코퍼스 바꾸기 (예: 판례에서 반대·별개의견 빼기)

방법은 두 가지.

- **모델에게 보여 줄 때만 빼기:** 지금은 `llm.build_prompt_aligned`가 반대·별개의견 부분 앞에 "【판례 결론 아님】"을 붙임(`llm.DISSENT`). 여기서 그 부분을 잘라 내면 검색은 그대로 두고 모델이 보는 텍스트만 바뀜. 캐시를 건드리지 않아 가장 빠름.
- **검색 대상에서부터 빼기:** `prepare.py` 옵션으로 변형 코퍼스를 만들고, 실험할 때 `CORPUS=<태그>`로 고름. 처리 방식은 legalAI 레포의 `majority_only`·`majority_only_const`·`dedupe_const`·`const_reasons`와 같음(`src/opinions.py`는 그 레포에서 옮겨 옴).

  | 옵션 | 하는 일 |
  |---|---|
  | `--majority-only 공법,형사법,민사법` | 고른 과목만 판례 요지에서 반대·별개·보충의견을 빼고 다수의견만 남김(의견 표시가 있는 전합 판결만 바뀜). 공법은 행정 판결 + 헌재 결정이며, 헌재 결정요지는 법정의견만 남김(주문과 맞는 의견 기준). `헌재`·`행정`을 따로 줄 수도 있음: `--majority-only 헌재`(태그 `maj-const`)는 헌재만, `행정`(태그 `maj-adm`)은 대법원 행정 판결만 |
  | `--dedupe-const` | 선고일자와 이유가 같은 헌재 결정(병합 사건 등)은 하나만 남김. 결정요지가 있는 쪽 우선 |
  | `--const-reasons` | 헌재 결정 이유의 법정의견 부분을 800자 이하 문단으로 잘라 검색 문서로 추가(`source` = `헌재/이유`, 결정요지가 있는 결정만) |

  ```bash
  python src/prepare.py --majority-only 공법,민사법 --dedupe-const   # → data/processed/corpus_maj-pub+civ_dedup.jsonl
  CORPUS=maj-pub+civ_dedup python src/run.py $OPTS                   # → outputs/c-maj-pub+civ_dedup_<이름>.jsonl
  CORPUS=maj-pub+civ_dedup ./run_final.sh                            # 1–4단계 전체
  ```

  - 기본 `corpus.jsonl`은 옵션 없이 실행할 때만 다시 쓰이고 내용도 전과 같음. `CORPUS`를 비우면 모든 것이 지금과 똑같음.
  - 변형 코퍼스는 BM25 토큰(`bm25_tokens_<태그>_<해시>.pkl`), 문서 임베딩(`data/index/<모델>_512_<문서 수>_<태그>_<해시>.npy`), 2단계 원문 찾기(`item_sources_<태그>.jsonl`)를 따로 만듦. 해시는 본문 기준이라 `opinions.py`를 고치면 캐시가 저절로 새로 만들어짐. 지울 파일 없음.
  - 결과 이름 앞에 `c-<태그>_`가 붙음. `factcheck.py`·`revote.py --from`이나 `run.py --route-from`에 다른 코퍼스의 결과를 주면 멈춤(문서 id가 겹쳐서 섞이면 오류 없이 다른 본문이 붙기 때문). `c-`로 시작하지 않는 이름을 주면 `c-<태그>_`를 자동으로 붙이므로 README의 `S1`을 그대로 써도 됨.
  - 태그는 `prepare.py`가 옵션에서 정함(`corpus_tag`): `maj-` + 켠 과목(`pub`·`adm`·`const`, `crim`, `civ`를 `+`로) + `_dedup` + `_creason`. 예: `--majority-only 형사법,민사법` → `maj-crim+civ`. 마지막 줄에 `CORPUS=<태그> python src/run.py ...`를 출력함.
  - `CORPUS`는 `src/corpus.py`가 import될 때 한 번 읽음. 그래서 모든 스크립트에 같은 값이 가야 하고, 셸에서는 `export CORPUS=<태그>`를 한 번 하거나 명령마다 앞에 붙임. Colab에서는 `os.environ['CORPUS'] = '<태그>'`(또는 `%env CORPUS=<태그>`)로 지정해야 `!python`에 전달됨.
  - 새 스크립트가 코퍼스를 읽을 때는 `corpus.jsonl`을 직접 열지 말고 `corpus.load_corpus()`, 원문 찾기 결과는 `corpus.item_sources_path()`, 이전 결과 이름은 `corpus.check_from()`을 씀.
  - 지금까지의 결과(1–4단계, `maj-civ` 84.22 / `maj-pub+crim+civ` 83.78 / `maj-const` 81.33, 같은 시기 기본 코퍼스 재실행 84.89)는 README의 [다수의견 필터](README.md#다수의견-필터-변형-코퍼스) 표 참고.
  - 참고 수치(2026-11 데이터): 다수의견 필터로 바뀌는 판결 362건(형사 143건 포함), 법정의견 필터로 바뀌는 헌재 결정 1,531건. 중복 헌재 결정 39건은 모두 결정요지가 없는 쪽이라, 결정요지만 쓰는 지금 코퍼스에서는 `--dedupe-const`가 결과를 바꾸지 않음. `--const-reasons`는 이유 문단 약 7만 개를 더해 문서 임베딩 시간이 2배 이상 늘어남.

## 5. 1단계를 바꾼 뒤 2–4단계 얹기

2–4단계는 어떤 1단계 결과 위에도 얹을 수 있음. `S1`에 새 1단계 실행 이름을, `OPTS`에 그 실행의 옵션을 넣음.

```bash
python src/run.py $OPTS --refs --source-first --route-from $S1    # 2단계 → ${S1}_refs_sf70_rt
python src/factcheck.py --from ${S1}_refs_sf70_rt                 # 3단계 → ..._fc
python src/revote.py --from ${S1}_refs_sf70_rt_fc                 # 4단계 → ..._fc_vote4
```

`factcheck.py`와 `revote.py`는 근거 정렬 프롬프트(`--prompt aligned`) 형식의 답변을 전제로 함.

변형 코퍼스(`CORPUS=<태그>`)로 1단계를 돌렸다면 2–4단계도 같은 `CORPUS`로 실행함. 위 명령의 `$S1`은 `c-` 없이 그대로 써도 `c-<태그>_`가 자동으로 붙음.

## 6. 결과 비교

```bash
D=outputs,results/final,results/ablation     # 새로 돌린 결과와 레포에 저장된 결과를 함께 봄 (같은 이름이면 앞 폴더 우선)
python src/compare.py --dir $D --base <기준 실행> --runs <비교할 실행,...> --years 2024,2025   # dev: 설정 고르기용
python src/compare.py --dir $D --base <기준 실행> --runs <비교할 실행,...> --years 2026        # test: 마지막 확인용
python src/compare.py --dir results/ablation --base bm25_k5 --md                              # 저장된 ablation 전체
```

- 표의 "이김 : 짐"은 기준 실행과 비교해 새로 맞힌 문항 수 : 새로 틀린 문항 수.
- p값은 McNemar 검정 결과로, 그 차이가 우연히 생겼을 확률. 보통 0.05 아래면 우연이 아니라고 봄.
- 같은 설정을 다시 돌려도 약 ±2%p(9문항 안팎) 흔들림. 1단계는 7번 돌려 평균 82.00%, 표준편차 1.39%p였고, 저장된 1단계(84.67%)는 그 범위의 맨 위임. 그래서 1단계를 바꾼 실험은 재실행(`results/rerun`, 82.22%)과도 비교하고, 그보다 작은 차이는 한 번 더 돌려 보거나 dev·test 방향이 같은지 확인해야 함.
- 4단계처럼 temperature를 올려 여러 번 푸는 실험은 표본을 어떻게 고르느냐에 따라 결과가 달라짐. 표본 파일은 끝난 순서대로 쌓여 앞쪽에 잘 맞는 표본이 몰리므로, 앞에서 n개를 자르지 말 것(`revote.pick` 참고).
- 설정은 dev로 고르고 test는 보고에만 씀.
- 1단계를 기준으로 비교할 때는 `--base bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln`(`results/final`에 있음). `--runs`를 빼면 폴더의 모든 실행이 표에 나옴.
- `report.py`는 최종 시스템의 실행 이름이 고정돼 있어 4단계 표 전용. 변형 코퍼스로 4단계를 돌린 결과는 `CORPUS=<태그> python src/report.py`로 봄(기본 폴더가 `outputs`로 바뀜). 새 실험 비교는 `compare.py`로 함.

## 7. 비용과 시간

| 실행 (450문항) | API 비용 | 시간 |
| --- | --- | --- |
| 검색 없음, 또는 문제 전체 글로 문서 5개 | 약 $0.35 | 20–30분 |
| 보기·선지별 검색 + 확장 + 근거 정렬 (문서 5개) | 약 $0.48 | 30–40분 |
| 1단계 (자료 고르기 포함) | $0.85 | 30–40분 |
| 2단계 / 3단계 / 4단계 | $0.22 / $0.11 / $0.54 | 약 10 / 5 / 10분 |
| `--solver item` (보기·선지마다 따로 판정) | 약 $1.32 | |

처음 한 번은 BM25 토큰 만들기(CPU 약 10분)와 임베딩 모델별 문서 임베딩(T4 20–40분)이 더 걸림. 쿼리 확장문은 저장된 파일을 쓰므로 비용이 들지 않음.

## 8. Colab에서 실험하기

Colab 런타임이 끊기면 `/content`가 지워지므로, 실행 결과와 임베딩을 Drive에 저장되게 해 둠. `final_system_colab.ipynb`의 0번 셀(코드 받기) 다음에 아래 셀을 넣어 실행함.

```python
import os, shutil
from google.colab import drive
drive.mount('/content/drive')
CACHE = '/content/drive/MyDrive/legalRAG_cache'      # 각자 Drive 경로
for d in ['outputs', 'data/index']:
    os.makedirs(f'{CACHE}/{d}', exist_ok=True)
    if not os.path.islink(d):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.dirname(d) or '.', exist_ok=True)
        os.symlink(f'{CACHE}/{d}', d)
```

그다음 노트북 2번의 데이터 준비 셀과 3번의 API 키 셀을 실행하고, 원하는 `run.py` 명령을 실행함. GPU 런타임은 임베딩 검색이나 리랭커를 쓸 때만 필요함(BM25만 쓰면 CPU로 충분).

변형 코퍼스로 돌릴 때는 데이터 준비 셀 다음에 아래 셀을 넣음. `data/processed`는 Drive에 연결되지 않으므로 런타임이 바뀔 때마다 `prepare.py`(약 3분)와 BM25 토큰(약 10분)을 다시 만듦. 문서 임베딩은 `data/index`라 Drive에 남음.

```python
!python src/prepare.py --majority-only 형사법,민사법
os.environ['CORPUS'] = 'maj-crim+civ'     # 파이썬 변수가 아니라 환경변수로 줘야 !python에 전달됨
```

## 9. 결과 공유

```bash
python tools/pack_results.py outputs <실행 이름> [<실행 이름> ...]   # results/ablation/<이름>.jsonl.gz로 압축
```

`main`에는 팀에서 합의한 결과만 올리고, 개인 실험은 각자 브랜치(`git checkout -b <이름>`)에 커밋함.
