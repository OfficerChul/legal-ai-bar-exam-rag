"""Dense 검색. sentence-transformers 모델을 이름(별칭)으로 바꿔 끼우고, 문서 임베딩은 파일로 캐시한다.

후보 선정 근거 (README '모델 후보' 참고)
  kure      nlpai-lab/KURE-v1           bge-m3를 한국어 검색으로 파인튜닝, MTEB-ko-retrieval 1위
  bge-m3    BAAI/bge-m3                 KURE의 원본. 다국어 기준선
  arctic-ko dragonkue/snowflake-arctic-embed-l-v2.0-ko  교철님 B1과 같은 모델 (재현 확인용)
  qwen3-0.6b / qwen3-4b  Qwen/Qwen3-Embedding-*   MTEB 다국어 상위, instruction 지원
  e5-inst   intfloat/multilingual-e5-large-instruct
  kanana    kakaocorp/kanana-2-3b-embedding  3B·2560차원. 팀원 실험(dense 단독)에서 공법 78.3%로 가장 높았음.
            원격 코드(trust_remote_code)를 쓰므로 팀원 레포와 같은 리비전으로 고정. 쿼리·문서 접두어 없음(모델 카드)
"""
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "index"

LEGAL_TASK = "Given a Korean bar exam question, retrieve relevant Korean statutes and court precedents"

# 별칭: {"hf": 모델 id, "query_prompt": 쿼리 앞 문자열, "doc_prompt": 문서 앞 문자열, "max_len": 입력 토큰(기본 512),
#        "batch_size", "bf16": L4·A100에서 BF16, "load": SentenceTransformer 추가 인자}
# 문서 임베딩은 data/index/<별칭>_<max_len>_<문서 수>.npy에 캐시된다. 항목을 바꾸면 그 파일을 지울 것
# 변형 코퍼스(CORPUS=<태그>)는 문서 수가 같아도 본문이 달라 <문서 수>_<태그>_<본문 해시>.npy로 따로 둔다 (corpus.cache_suffix)
MODELS = {
    "kure": {"hf": "nlpai-lab/KURE-v1"},
    "bge-m3": {"hf": "BAAI/bge-m3"},
    "arctic-ko": {"hf": "dragonkue/snowflake-arctic-embed-l-v2.0-ko", "query_prompt": "query: "},
    "qwen3-0.6b": {"hf": "Qwen/Qwen3-Embedding-0.6B", "query_prompt": f"Instruct: {LEGAL_TASK}\nQuery:"},
    "qwen3-4b": {"hf": "Qwen/Qwen3-Embedding-4B", "query_prompt": f"Instruct: {LEGAL_TASK}\nQuery:"},
    "e5-inst": {"hf": "intfloat/multilingual-e5-large-instruct", "query_prompt": f"Instruct: {LEGAL_TASK}\nQuery: "},
    "kanana": {"hf": "kakaocorp/kanana-2-3b-embedding", "bf16": True, "batch_size": 8,  # 3B라 T4 메모리에 맞춤
               "load": {"revision": "2c85dbe61af8ff033d2c9d46a686c665153069aa", "trust_remote_code": True}},
}


def doc_text(d):
    # 판시사항(쟁점) + 요지. 제목은 사건번호라 의미가 없지만 조문은 '민법 제110조(...)' 형태라 넣는다
    return "\n".join(x for x in (d["title"], d["issue"], d["text"]) if x)


class DenseRetriever:
    def __init__(self, name, corpus, max_len=512, batch_size=32, device=None, cache_key=None):
        """cache_key: 문서 임베딩 캐시 이름 꼬리표. None이면 지금 코퍼스 기준 (corpus.cache_suffix)"""
        import torch
        from sentence_transformers import SentenceTransformer

        cfg = MODELS[name]
        self.name, self.cfg = name, cfg
        batch_size = self.batch_size = cfg.get("batch_size", batch_size)
        max_len = cfg.get("max_len", max_len)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(cfg["hf"], device=device, **cfg.get("load", {}))
        if device == "cuda":
            # BF16으로 학습된 모델은 BF16 연산이 되는 GPU(L4·A100, compute capability 8 이상)에서 BF16으로, T4에서는 FP16으로
            if cfg.get("bf16") and torch.cuda.get_device_capability()[0] >= 8:
                self.model.to(torch.bfloat16)
            else:
                self.model.half()
        self.model.max_seq_length = max_len

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        if cache_key is None:
            from corpus import cache_suffix
            cache_key = cache_suffix(corpus)
        path = INDEX_DIR / f"{name}_{max_len}_{len(corpus)}{cache_key}.npy"
        if path.exists():
            emb = np.load(path)
        else:
            # 길이순 정렬은 sentence-transformers가 내부에서 해 주므로 그대로 넘긴다
            emb = self._encode([doc_text(d) for d in corpus], batch_size=batch_size, show_progress_bar=True,
                               prompt=cfg.get("doc_prompt"))  # 예: e5 계열 "passage: "
            np.save(path, emb)

        self.by_subject, self.statutes = {}, {}
        for subj in {d["subject"] for d in corpus}:
            idx = [i for i, d in enumerate(corpus) if d["subject"] == subj]
            self.by_subject[subj] = ([corpus[i] for i in idx], emb[idx].astype(np.float32))
            st = [i for i in idx if corpus[i]["id"].startswith("st-")]  # 조문만 따로 검색 (--statute-k)
            self.statutes[subj] = ([corpus[i] for i in st], emb[st].astype(np.float32))

        # 문제·지문 쿼리는 실험마다 같으므로 임베딩을 캐시한다. CPU에서 긴 쿼리 하나에 5초씩 걸려서 필요
        self.query_cache_path = INDEX_DIR / f"{name}_{max_len}_queries.pkl"
        self.query_cache = pickle.loads(self.query_cache_path.read_bytes()) if self.query_cache_path.exists() else {}

    def _encode(self, texts, **kwargs):
        vecs = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, **kwargs).astype(np.float32)
        if np.isnan(vecs).any():
            raise RuntimeError(f"{self.name}: FP16 임베딩에 NaN이 생김 → L4/A100(BF16 지원) 런타임에서 실행할 것")
        # 반정밀도 출력은 길이가 정확히 1이 아니므로 다시 정규화 (팀원 레포와 같은 처리)
        return (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype(np.float16)

    def prefetch(self, queries):
        """캐시에 없는 쿼리를 길이순 배치로 미리 임베딩하고 저장한다 (끊겨도 배치 단위로 남음)."""
        todo = sorted({q for q in queries if q not in self.query_cache}, key=len)
        if not todo:
            return
        prompt = self.cfg.get("query_prompt")
        for i in tqdm(range(0, len(todo), self.batch_size), desc=f"query-embed {self.name}"):
            chunk = todo[i:i + self.batch_size]
            vecs = self._encode(chunk, prompt=prompt)
            self.query_cache.update(zip(chunk, vecs))
            self.query_cache_path.write_bytes(pickle.dumps(self.query_cache))

    def encode_queries(self, queries):
        self.prefetch(queries)
        return np.stack([self.query_cache[q] for q in queries]).astype(np.float32)

    def search(self, query, subject, k, statutes=False):
        return self.search_batch([query], subject, k, statutes)[0]

    def search_batch(self, queries, subject, k, statutes=False):
        docs, emb = (self.statutes if statutes else self.by_subject)[subject]
        scores = self.encode_queries(queries) @ emb.T
        top = np.argsort(-scores, axis=1)[:, :k]
        return [[docs[i] for i in row] for row in top]
