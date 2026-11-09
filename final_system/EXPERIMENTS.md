# 실험 가이드

이 시스템 위에서 ablation을 돌리거나 구성 요소(임베딩, 리랭커, 프롬프트, 코퍼스)를 바꿔 볼 때 볼 문서. 명령은 모두 `final_system/`에서 실행한다.

## 1. 실행 한 번의 흐름

```
data/processed/exam.jsonl (450문항)
 → pipeline.queries_for     질의 구성: 문항 전체(k) + 쿼리 확장문(k) + 지문별(k-option)
 → 검색기별 상위 cand개     retrieve.BM25Retriever, dense.DenseRetriever
 → pipeline.rrf             검색기 결과 융합 (RRF_K = 60)
 → (리랭커)                 rerank.py
 → 질의별 상위 k / k-option, 합집합 + 문서마다 검색 출처 태그
 → (llm.select_docs)        LLM 문서 선택 (--select)
 → llm.ask                  답변 프롬프트 (--prompt), 마지막 줄 '정답: N' 파싱
 → outputs/<실행 이름>.jsonl
```

실행 이름은 옵션으로 자동으로 정해진다(`run.py`의 `auto_name`). 예: `--retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned` → `bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln`. 같은 이름의 결과가 이미 있으면 실행하지 않고 건너뛴다. 옵션이 아니라 코드를 고쳐서 실험할 때는 이름이 그대로이므로 반드시 `--name`을 따로 준다.

## 2. 코드 지도

| 바꾸려는 것 | 파일 | 위치 |
| --- | --- | --- |
| 임베딩 모델 | `src/dense.py` | `MODELS` |
| 리랭커 | `src/rerank.py` | `CROSS_ENCODERS`, `QWEN3`, `load_reranker` |
| 질의 구성, 융합, 리랭크 적용 방식 | `src/pipeline.py` | `queries_for`, `rrf`, `_fuse_rerank`, `retrieve` |
| 지문 분리 (①–⑤, ㄱ–ㅁ) | `src/retrieve.py` | `option_items` |
| BM25 토큰화 | `src/retrieve.py` | `BM25Retriever` |
| 답변 프롬프트 | `src/llm.py` | `SYSTEM_ALIGNED`, `build_prompt_aligned`, `ask` |
| 문서 선택 프롬프트 | `src/llm.py` | `SELECT`, `select_docs` |
| 쿼리 확장 프롬프트 | `src/llm.py` | `EXPAND` (바꾸면 `data/processed/expansions.jsonl` 삭제) |
| 코퍼스 구성 (어떤 텍스트를 색인할지) | `src/prepare.py` | `build_court_docs`, `build_statute_docs` |
| 임베딩·리랭커에 넣는 문서 텍스트 | `src/dense.py` | `doc_text` |
| 실행 옵션, 실행 이름 | `src/run.py` | `main`, `auto_name` |
| 2–4단계 | `src/run.py --route-from`, `src/factcheck.py`, `src/revote.py` | |

## 3. `run.py` 주요 옵션

| 옵션 | 기본값 | 내용 |
| --- | --- | --- |
| `--retrievers` | (없음 = B0) | 쉼표로 구분. `bm25` 또는 `dense.MODELS`의 별칭 |
| `--k` | 5 | 문항 전체·확장문 질의당 문서 수 |
| `--per-option`, `--k-option` | 끔, k//2 | 지문별 질의와 지문당 문서 수 |
| `--expand` | 끔 | 쿼리 확장문을 질의로 추가 (캐시 사용) |
| `--cand` | 50 | 검색기별 후보 수 (RRF·리랭커 입력) |
| `--reranker`, `--rerank-pool` | 끔 | 4절 참고 |
| `--item-reranker`, `--item-cand`, `--item-rerank-len` | 끔, 30, 2048 | 지문 질의만 리랭크 |
| `--select` | 0 | LLM이 최대 N개 문서를 고른 뒤 답변 |
| `--prompt` | plain | `aligned` = 근거 정렬 프롬프트 |
| `--refs`, `--source-first` | 끔 | 참조조문 표시, 원문 문서 우선 배치 (2단계 구성) |
| `--route-from` | | 2단계: 지정한 실행에서 원문 문서가 빠진 문항만 다시 푼다 |
| `--retrieval-only` | | LLM 호출 없이 검색 결과만 저장 (무료) |
| `--limit` | 0 | 앞에서 N문항만. 앞쪽은 2024년 공법이라 정확도 비교에는 쓰지 않는다 |
| `--workers` | 32 | 동시 API 요청 수. 답 파싱 실패가 늘면 줄인다 |
| `--name`, `--force` | | 실행 이름 지정, 기존 결과 덮어쓰기 |

중단된 실행은 같은 명령을 다시 실행하면 `outputs/<이름>.partial.jsonl`에서 이어서 푼다.

## 4. 자주 할 실험

### 임베딩 모델 추가

`src/dense.py`의 `MODELS`에 별칭을 추가한다.

```python
"bge-m3-ko": {"hf": "dragonkue/BGE-m3-ko"},
"me5-large": {"hf": "intfloat/multilingual-e5-large", "query_prompt": "query: ", "doc_prompt": "passage: "},
"big-model": {"hf": "org/model-3b", "bf16": True, "batch_size": 8, "max_len": 1024},
```

- `query_prompt`, `doc_prompt`: 모델 카드가 요구하는 접두어. 문서 쪽에는 `doc_text`(사건번호 + 판시사항 + 요지)가 들어간다.
- 첫 실행에서 코퍼스 5만 건을 임베딩해 `data/index/<별칭>_<max_len>_<문서 수>.npy`에 캐시한다. T4에서 0.5B급은 20–40분 걸린다. 3B 이상은 L4·A100 런타임에서 `"bf16": True`로 돌린다(T4의 FP16에서 NaN이 나면 오류로 멈춘다).
- `MODELS` 항목을 바꾼 뒤 다시 돌릴 때는 해당 `.npy`와 `<별칭>_<max_len>_queries.pkl`을 지운다.

```bash
python src/run.py --retrievers me5-large --retrieval-only --limit 5    # 임베딩·검색만 확인 (무료)
python src/run.py --retrievers me5-large                               # 단독, 문항 전체 질의, k=5 (검색기 비교표와 같은 조건)
python src/run.py --retrievers bm25,me5-large                          # 하이브리드
python src/run.py --retrievers bm25,me5-large --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned   # 1단계 구성에서 교체
python src/compare.py --dir outputs,results/ablation --base bm25+arctic-ko_k5 --years 2024,2025 \
    --runs bm25+arctic-ko_k5,me5-large_k5,bm25+me5-large_k5
```

### 리랭커 붙이기

적용 방식이 세 가지다. 모두 `src/pipeline.py`에서 처리한다.

| 옵션 | 동작 | 비고 |
| --- | --- | --- |
| `--reranker X` | 질의마다 RRF 후보 `cand`개를 다시 정렬해 상위 k | 입력 512 tok. 지문별 질의를 쓰면 문항당 7질의 × 50쌍이라 큰 모델은 매우 느리다 |
| `--reranker X --rerank-pool N` | 문항당 1회: 질의별 상위 2k를 모아 문항 전체 기준으로 정렬, N개만 남김 | 호출이 적다 |
| `--item-reranker X --item-cand 30 --item-rerank-len 2048` | 지문 질의만 RRF 상위 30개를 다시 정렬 | EVE 실험 방식. 긴 입력 지원 |

`X`에는 `rerank.py`의 별칭(`bge-v2-m3`, `bge-v2-m3-ko`, `qwen3-0.6b`, `qwen3-4b`)이나 Hugging Face cross-encoder id를 쓴다. Qwen3-Reranker는 cross-encoder가 아니라 yes/no 로짓 방식이므로 반드시 별칭으로 지정한다.

```bash
python src/run.py --retrievers bm25,arctic-ko --per-option --expand --prompt aligned --reranker BAAI/bge-reranker-v2-m3
python src/run.py --retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned \
    --item-reranker qwen3-0.6b --item-rerank-len 2048
python src/run.py --retrievers bm25,arctic-ko --k 10 --k-option 4 --per-option --expand --select 12 --prompt aligned \
    --item-reranker ysmeta/EVE-Rerank-1.0-Legal
```

cross-encoder가 아닌 리랭커(LLM 기반 등)는 `scores(query, docs) -> list[float]`만 있는 클래스를 `rerank.py`에 만들고 `load_reranker`와 `run.py`의 `--item-reranker` 분기에서 이름으로 고르게 하면 된다. 문서 텍스트는 `dense.doc_text(d)`를 쓴다.

LLM 호출 전에 검색 지표만 비교하려면 `src/eval_rerank.py`를 쓴다(무료, GPU 권장). 원문 문장(포함도 ≥ 0.7)이 있는 지문에서 그 문서가 지문별 상위 4위 안에 드는 비율을 잰다.

```bash
python src/eval_rerank.py --rerankers qwen3-0.6b,ysmeta/EVE-Rerank-1.0-Legal --limit 150 --cand 30 --max-len 2048 --batch 4
```

이 지표는 원문 문장이 있는 지문(전체의 약 32%)만 다루고 글자 겹침에 유리하다. EVE는 이 지표를 62.0 → 90.0%로 올렸지만 정답률은 84.67 → 80.89%로 떨어졌으므로, 판단은 정답률로 한다.

### 답변 프롬프트 바꾸기

`llm.py`의 `SYSTEM_ALIGNED`를 직접 고치면 최종 시스템도 바뀐다. 새 스타일로 추가하는 편이 안전하다.

1. `llm.py`에 새 시스템 프롬프트와 프롬프트 빌더를 만들고 `ask()`의 `style` 분기에 추가
2. `run.py`의 `--prompt` choices와 `auto_name`의 `{"aligned": "aln"}` 매핑에 새 스타일 추가
3. `python src/run.py <1단계 옵션에서 --prompt만 교체>`

지문별 근거 정렬 형식(`[①] 근거 / 대조 / 판정`)을 바꾸면 `verify.py`와 `factcheck.py`의 응답 파싱(`verify.blocks`, `check_item`)이 맞지 않을 수 있다.

### 코퍼스 바꾸기 (예: 반대·별개의견 제거)

두 가지 방법이 있다.

- 프롬프트 단계에서만 빼기: `llm.build_prompt_aligned`는 지금 반대·별개의견 구간 앞에 `【판례 결론 아님】`을 붙인다(`llm.DISSENT`). 이 부분에서 해당 구간을 잘라내면 검색은 그대로 두고 LLM에 보이는 텍스트만 바뀐다. 캐시를 건드리지 않아 가장 빠르다.
- 색인 단계부터 빼기: `prepare.py`의 `build_court_docs`에서 `text`를 가공하고 `python src/prepare.py`를 다시 실행한다. 의견 구분 표시는 `sources.OPINION` 정규식을 참고. 이 경우 아래 캐시를 지워야 한다.
  - `data/processed/bm25_tokens.pkl` (BM25 토큰, 재생성 약 10분)
  - `data/index/*.npy` (문서 임베딩. 파일 이름에 문서 수만 들어가서 수가 같으면 옛 임베딩을 그대로 쓴다)
  - `data/processed/item_sources.jsonl` (2단계 원문 매칭, 없으면 자동으로 다시 만든다)

## 5. 1단계를 바꾼 뒤 2–4단계 얹기

2–4단계는 어떤 1단계 결과 위에도 얹을 수 있다. `S1`을 새 1단계 실행 이름으로, `OPTS`를 그 실행의 옵션으로 바꾼다.

```bash
python src/run.py $OPTS --refs --source-first --route-from $S1    # 2단계 → ${S1}_refs_sf70_rt
python src/factcheck.py --from ${S1}_refs_sf70_rt                 # 3단계 → ..._fc
python src/revote.py --from ${S1}_refs_sf70_rt_fc                 # 4단계 → ..._fc_vote4
```

`factcheck.py`와 `revote.py`는 근거 정렬 프롬프트(`--prompt aligned`) 형식의 응답을 전제로 한다.

## 6. 평가

```bash
D=outputs,results/final,results/ablation     # 새 실행과 저장된 결과를 함께 비교 (같은 이름이면 앞 폴더 우선)
python src/compare.py --dir $D --base <기준 실행> --runs <비교할 실행,...> --years 2024,2025   # dev: 설정 선택용
python src/compare.py --dir $D --base <기준 실행> --runs <비교할 실행,...> --years 2026        # test: 마지막 보고용
python src/compare.py --dir results/ablation --base bm25_k5 --md                              # 저장된 ablation 전체
```

- 1단계를 기준으로 할 때는 `--base bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln`(`results/final`)을 쓴다. `--runs`를 빼면 폴더의 모든 실행이 나온다.
- 비교 열은 기준 대비 새로 맞힌 문항 : 새로 틀린 문항과 McNemar 정확검정 p값이다.
- 같은 설정을 다시 돌려도 약 ±2%p(9문항 안팎) 변한다. 그보다 작은 차이는 재실행으로 확인하거나 dev·test 방향이 같은지 본다.
- 설정은 dev로 고르고 test는 보고에만 쓴다.
- `report.py`는 최종 시스템의 실행 이름을 고정해 두고 단계별 표를 만든다. 새 실험의 비교는 `compare.py`로 한다.

## 7. 비용과 시간

| 실행 (450문항) | API | 시간 |
| --- | --- | --- |
| B0, 문항 전체 질의 k=5 | 약 $0.35 | 20–30분 |
| 지문별 + 확장 + 근거 정렬 (k=5) | 약 $0.48 | 30–40분 |
| 1단계 (문서 선택 포함) | $0.85 | 30–40분 |
| 2단계 / 3단계 / 4단계 | $0.22 / $0.11 / $0.54 | 약 10 / 5 / 10분 |
| `--solver item` | 약 $1.32 | |

처음 한 번은 BM25 토큰화(CPU 약 10분)와 dense 모델별 문서 임베딩(T4 20–40분)이 추가된다. 쿼리 확장은 `data/processed/expansions.jsonl` 캐시를 쓰므로 비용이 들지 않는다.

## 8. Colab에서 실험하기

Colab 런타임이 끊기면 `/content`가 지워지므로 실행 결과와 임베딩 캐시를 Drive에 둔다. `final_system_colab.ipynb`의 0번 셀(코드 받기) 다음에 아래 셀을 넣는다.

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

그다음 노트북 2번의 데이터 준비 셀과 3번의 API 키 셀을 실행하고, 원하는 `run.py` 명령을 실행한다. GPU 런타임은 dense 검색기나 리랭커를 쓸 때만 필요하다(BM25만 쓰는 실행은 CPU로 충분).

## 9. 결과 공유

```bash
python tools/pack_results.py outputs <실행 이름> [<실행 이름> ...]   # results/ablation/<이름>.jsonl.gz로 압축
```

`main`에는 합의한 결과만 올리고, 개인 실험은 각자 브랜치(`git checkout -b <이름>`)에 커밋한다.
