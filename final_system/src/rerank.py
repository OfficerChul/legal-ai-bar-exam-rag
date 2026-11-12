"""리랭커. 후보 문서를 (쿼리, 문서) 쌍으로 다시 점수 매겨 상위만 남긴다.

  bge-v2-m3     BAAI/bge-reranker-v2-m3          다국어 cross-encoder 기준선
  bge-v2-m3-ko  dragonkue/bge-reranker-v2-m3-ko  한국어 파인튜닝판
  qwen3-0.6b / qwen3-4b  Qwen/Qwen3-Reranker-*   yes/no 로짓 방식. 교철님 실험 최고 성능(4B)
  rerank-3 / rerank-3-lite  MongoDB(Voyage AI) API   GPU 불필요, 입력 32K 토큰. 키: OPENROUTER_API_KEY 또는 VOYAGE_API_KEY
"""
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from dense import INDEX_DIR, doc_text

CROSS_ENCODERS = {
    "bge-v2-m3": "BAAI/bge-reranker-v2-m3",
    "bge-v2-m3-ko": "dragonkue/bge-reranker-v2-m3-ko",
}
QWEN3 = {
    "qwen3-0.6b": "Qwen/Qwen3-Reranker-0.6B",
    "qwen3-4b": "Qwen/Qwen3-Reranker-4B",
}
RERANKERS = [*CROSS_ENCODERS, *QWEN3]

LEGAL_INSTRUCT = "주어진 변호사시험 문제(또는 지문)의 정오를 판단하는 데 필요한 법조문이나 판례인지 판단하라"


class CrossEncoderReranker:
    def __init__(self, name, max_len=512, batch_size=16):
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(CROSS_ENCODERS.get(name, name), max_length=max_len)  # 별칭 또는 Hugging Face id
        if torch.cuda.is_available():
            self.model.model.half()
        self.batch_size = batch_size

    def scores(self, query, docs):
        return self.model.predict([(query, doc_text(d)) for d in docs], batch_size=self.batch_size).tolist()


class Qwen3Reranker:
    """Qwen3-Reranker 모델 카드의 공식 사용법을 그대로 따른다."""
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
              "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
              "<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, max_len=1024, batch_size=8, dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        hf = QWEN3[name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(hf, padding_side="left")
        dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=dtype).to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_len, self.batch_size = max_len, batch_size

    def _inputs(self, pairs):
        body_len = self.max_len - len(self.prefix_ids) - len(self.suffix_ids)
        enc = self.tok(pairs, padding=False, truncation="longest_first", max_length=body_len,
                       return_attention_mask=False)
        enc["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in enc["input_ids"]]
        enc = self.tok.pad(enc, padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def scores(self, query, docs):
        pairs = [f"<Instruct>: {LEGAL_INSTRUCT}\n<Query>: {query}\n<Document>: {doc_text(d)}" for d in docs]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                logits = self.model(**self._inputs(pairs[i:i + self.batch_size])).logits[:, -1, :]
                yn = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                out += self.torch.log_softmax(yn, dim=1)[:, 1].exp().tolist()
        return out


# MongoDB가 인수한 Voyage AI의 리랭커 API. 이름 끝에 -noinst를 붙이면 검색 지시문 없이 지문만 보낸다.
VOYAGE = ("rerank-3", "rerank-3-lite", "rerank-2.5", "rerank-2.5-lite")
VOYAGE_INSTRUCT = "변호사시험 지문의 정오를 판단하는 근거가 되는 판례나 법조문을 찾는다."


def is_voyage(name):
    return bool(name) and name.removesuffix("-noinst") in VOYAGE


class VoyageReranker:
    """MongoDB(Voyage AI) 리랭커 API. 점수는 (모델, 지시문, 검색어, 문서)마다 data/index/voyage_<이름>.jsonl에 캐시한다.
    같은 후보를 다시 매기면 API를 부르지 않으므로 eval_rerank.py와 run.py가 점수를 나눠 쓰고, 끊겨도 이어서 돈다.

    키 (먼저 있는 것을 쓴다):
      VOYAGE_API_KEY      MongoDB Atlas > AI Model APIs의 키(al-로 시작) → ai.mongodb.com, Voyage 대시보드 키 → api.voyageai.com.
                          모델마다 2억 토큰 무료지만, 결제 수단을 등록하지 않으면 분당 1만 토큰이라 후보 30개 요청(약 4만 토큰)도 못 보낸다.
      OPENROUTER_API_KEY  답변 모델과 같은 OpenRouter 키 → openrouter.ai의 voyageai/<모델>. 무료 토큰 없이 사용량만큼 과금.

    동시 요청 수: lite는 4개, rerank-3은 2개. OpenRouter에서 rerank-3은 분당 한도가 낮아 4개씩 보내면 429가 계속 나서 멈췄음.
    RERANK_WORKERS 환경 변수로 바꿀 수 있음.
    """

    def __init__(self, name, workers=None):
        self.name, self.model = name, name.removesuffix("-noinst")
        if os.getenv("VOYAGE_API_KEY"):
            self.key, self.via = os.getenv("VOYAGE_API_KEY"), "MongoDB"
            base = os.getenv("VOYAGE_BASE_URL") or ("https://ai.mongodb.com/v1" if self.key.startswith("al-")
                                                    else "https://api.voyageai.com/v1")
            self.url, self.remote_model = base.rstrip("/") + "/rerank", self.model
        elif os.getenv("OPENROUTER_API_KEY"):
            self.key, self.via = os.getenv("OPENROUTER_API_KEY"), "OpenRouter"
            self.url, self.remote_model = "https://openrouter.ai/api/v1/rerank", f"voyageai/{self.model}"
        else:
            raise SystemExit("리랭커 API 키가 없습니다. OPENROUTER_API_KEY(답변 모델과 같은 키) 또는 VOYAGE_API_KEY를 넣어 주세요")
        self.instruct = "" if name.endswith("-noinst") else VOYAGE_INSTRUCT
        self.workers = workers or int(os.getenv("RERANK_WORKERS") or (4 if "lite" in self.model else 2))
        self.tokens, self.cost, self.recorded, self.retries = 0, 0.0, None, 0
        self.lock = threading.Lock()
        self.pause_until = 0.0  # 한도에 걸리면 모든 스레드가 이 시각까지 쉰다
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        self.cache_path = INDEX_DIR / f"voyage_{name}.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.cache[r["k"]] = r["s"]
                    except (ValueError, KeyError):  # 기록 중 끊겨 잘린 마지막 줄
                        pass

    def _query(self, query):
        return f"{self.instruct}\n{query}" if self.instruct else query

    def _key(self, query, text):
        return hashlib.sha1(f"{self.model}\0{self._query(query)}\0{text}".encode("utf-8")).hexdigest()

    def _call(self, query, texts):
        import requests
        body = {"query": self._query(query), "documents": texts, "model": self.remote_model}
        if self.via == "MongoDB":
            body["truncation"] = True
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        err = None
        for attempt in range(40):  # 한도가 오래 풀리지 않아도 30분 넘게 기다렸다 다시 보낸다
            while (wait := self.pause_until - time.time()) > 0:
                time.sleep(wait)
            try:
                r = requests.post(self.url, headers=headers, json=body, timeout=180)
            except requests.RequestException as e:
                err, retry_after = e, None
            else:
                if r.status_code == 200:
                    j = r.json()
                    out = [None] * len(texts)
                    for x in j.get("data") or j.get("results") or []:  # MongoDB는 data, OpenRouter는 results
                        out[x["index"]] = x["relevance_score"]
                    if None in out:
                        raise RuntimeError(f"{self.via} 리랭커 응답에 빠진 문서가 있음: {str(j)[:300]}")
                    u = j.get("usage") or {}
                    with self.lock:
                        self.tokens += u.get("total_tokens") or 0
                        self.cost += u.get("cost") or 0
                    return out
                if r.status_code not in (429, 500, 502, 503, 504):  # 키 오류(401)·요청 오류(400)는 재시도해도 같음
                    raise RuntimeError(f"{self.via} 리랭커 API {r.status_code}: {r.text[:300]}")
                err, retry_after = f"HTTP {r.status_code}", r.headers.get("Retry-After")
            try:
                delay = min(120.0, float(retry_after))
            except (TypeError, ValueError):
                delay = min(60, 5 * 2 ** attempt)  # 5, 10, 20, 40, 60, 60, …초
            delay += random.uniform(0, 3)
            with self.lock:  # 분당 한도는 키 전체에 걸리므로 다른 스레드도 같이 쉬게 한다
                self.pause_until = max(self.pause_until, time.time() + delay)
                self.retries += 1
        raise RuntimeError(f"{self.via} 리랭커 API 재시도 40회 실패 ({err})")

    def _fill(self, query, docs):
        texts = [doc_text(d) for d in docs]
        keys = [self._key(query, t) for t in texts]
        miss = {}  # 캐시에 없는 문서만 보낸다 (점수는 검색어-문서 쌍마다 따로 매겨져 일부만 보내도 같음)
        for i, k in enumerate(keys):
            if k not in self.cache:
                miss.setdefault(k, i)
        if miss:
            idx = list(miss.values())
            s = self._call(query, [texts[i] for i in idx])
            with self.lock:
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    for i, x in zip(idx, s):
                        self.cache[keys[i]] = x
                        f.write(json.dumps({"k": keys[i], "s": x}) + "\n")
        return [self.cache[k] for k in keys]

    def scores(self, query, docs):
        if self.recorded is not None:  # 수집 단계: 필요한 (검색어, 후보)만 적어 두고 순서는 그대로
            self.recorded.append((query, list(docs)))
            return [0.0] * len(docs)
        return self._fill(query, docs)

    def start_recording(self):
        self.recorded = []

    def stop_recording(self):
        jobs, self.recorded = self.recorded or [], None
        return jobs

    def prefetch(self, jobs):
        """(검색어, 후보 문서) 목록의 점수를 병렬로 받아 캐시에 넣는다. 순서대로 부르면 문항 450개에 1시간 넘게 걸림."""
        from tqdm import tqdm
        todo = [(q, d) for q, d in jobs if any(self._key(q, doc_text(x)) not in self.cache for x in d)]
        print(f"[{self.name}] 리랭크 요청 {len(jobs)}건 중 캐시에 없는 {len(todo)}건을 {self.via} API로 보냄"
              f" (동시 {self.workers}개)", flush=True)
        if todo:
            with ThreadPoolExecutor(self.workers) as ex:
                list(tqdm(ex.map(lambda j: self._fill(*j), todo), total=len(todo), desc=self.name))
        print(f"[{self.name}] 이번에 쓴 토큰 {self.tokens:,}" + (f", 비용 ${self.cost:.4f}" if self.cost else "")
              + (f", 한도·서버 오류로 다시 보낸 횟수 {self.retries}" if self.retries else ""), flush=True)


def load_reranker(name):
    if is_voyage(name):
        return VoyageReranker(name)
    return Qwen3Reranker(name) if name in QWEN3 else CrossEncoderReranker(name)
