"""과목별 BM25 검색 (GPU 불필요). Kiwi 형태소 분석기로 토큰화한다.

pipeline.py에서 dense 검색기들과 RRF로 융합된다.
"""
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
from kiwipiepy import Kiwi
from scipy.sparse import csr_matrix
from tqdm import tqdm

_kiwi = Kiwi()
KEEP = ("NN", "VV", "VA", "XR", "SL", "SN", "SH")  # 명사·동사·형용사 어근·외국어·숫자·한자


def tokenize(text):
    return [t.form for t in _kiwi.tokenize(text) if t.tag.startswith(KEEP)]


OPTION = re.compile(r"[①②③④⑤]")


CHOICE_LINE = re.compile(r"(?:^|(?<=[\n\t]))[①②③④⑤]")  # 줄 처음·탭 뒤의 선지 표시만 ('위 ④의' 같은 본문 언급 제외)
ITEM = re.compile(r"(?:^|\n)\s*([ㄱㄴㄷㄹㅁㅂㅅ])\.\s*")
LABEL_ONLY = re.compile(r"^[ㄱ-ㅅ,\s()○×OX]*$")


def option_items(question):
    """지문별 쿼리와 라벨. ㄱ.~ㅁ. 지문이 있으면 그 지문들을, 없으면 ①~⑤ 선지를 쓴다. 반환: [(라벨, 지문)]

    예전에는 ①~⑤만 잘라서 '모두 고른 것은?'·조합형 문제(213문항)에서 'ㄱ, ㄴ, ㄷ' 같은 라벨 묶음이 쿼리가 됐다.
    토큰이 하나도 없으니 BM25 점수가 전부 0이 되고, 코퍼스 맨 앞 조문(민법 제1조 등)이 그대로 첨부됐다.
    """
    marks = list(CHOICE_LINE.finditer(question))
    start = next((m.start() for i, m in enumerate(marks)
                  if "".join(x.group() for x in marks[i:]) == "①②③④⑤"), None)
    body = question if start is None else question[:start]
    items = ITEM.split(body)[1:]
    if items:
        return [(lab, t.strip()) for lab, t in zip(items[::2], items[1::2]) if t.strip()]
    parts = re.split(f"({OPTION.pattern})", question if start is None else question[start:])[1:]
    return [(lab, t.strip()) for lab, t in zip(parts[::2], parts[1::2])
            if t.strip() and not LABEL_ONLY.match(t.strip())]


def split_options(question):
    return [t for _, t in option_items(question)]


CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


class SparseBM25:
    """rank_bm25.BM25Okapi와 같은 점수(k1=1.5, b=0.75, 음수 idf는 0.25×평균 idf)를 희소 행렬로 계산한다.

    rank_bm25는 쿼리 토큰마다 전체 문서를 파이썬 루프로 돌아 CPU 런타임에서 문항당 8초씩 걸렸다.
    문서×단어 BM25 가중치를 미리 만들어 두면 쿼리 점수는 행렬-벡터 곱 한 번이다.
    """

    def __init__(self, docs_tokens, k1=1.5, b=0.75, epsilon=0.25):
        self.vocab = {}
        rows, cols, tf = [], [], []
        for i, toks in enumerate(docs_tokens):
            for w, c in Counter(toks).items():
                rows.append(i)
                cols.append(self.vocab.setdefault(w, len(self.vocab)))
                tf.append(c)
        n = len(docs_tokens)
        doc_len = np.array([len(t) for t in docs_tokens], dtype=np.float64)
        rows, cols, tf = np.array(rows), np.array(cols), np.array(tf, dtype=np.float64)

        df = np.bincount(cols, minlength=len(self.vocab))
        idf = np.log(n - df + 0.5) - np.log(df + 0.5)
        idf[idf < 0] = epsilon * idf.mean()

        norm = k1 * (1 - b + b * doc_len / doc_len.mean())
        w = idf[cols] * tf * (k1 + 1) / (tf + norm[rows])
        self.matrix = csr_matrix((w, (rows, cols)), shape=(n, len(self.vocab)))

    def get_scores(self, query_tokens):
        # 같은 토큰이 쿼리에 여러 번 나오면 그만큼 더한다 (rank_bm25와 동일)
        q = Counter(t for t in query_tokens if t in self.vocab)
        if not q:
            return np.zeros(self.matrix.shape[0])
        idx = np.array([self.vocab[t] for t in q])
        return self.matrix[:, idx] @ np.array(list(q.values()), dtype=np.float64)


class BM25Retriever:
    def __init__(self, corpus):
        # 5만 건 형태소 분석은 수 분 걸리므로 첫 실행 때 토큰을 캐시한다 (corpus 바꾸면 pkl 삭제)
        # 변형 코퍼스(CORPUS=<태그>)는 id가 같아도 본문이 달라 bm25_tokens_<태그>_<본문 해시>.pkl로 따로 둔다
        from corpus import cache_suffix
        cache = CACHE_DIR / f"bm25_tokens{cache_suffix(corpus)}.pkl"
        if cache.exists():
            tokens = pickle.loads(cache.read_bytes())
        else:
            # 판시사항(쟁점)까지 색인에 포함 — ablation 후보
            tokens = {d["id"]: tokenize(f"{d['title']} {d['issue']} {d['text']}") for d in tqdm(corpus, desc="tokenize")}
            cache.write_bytes(pickle.dumps(tokens))
        self.by_subject, self.statutes = {}, {}
        for subj in {d["subject"] for d in corpus}:
            docs = [d for d in corpus if d["subject"] == subj]
            self.by_subject[subj] = (docs, SparseBM25([tokens[d["id"]] for d in docs]))
            st = [d for d in docs if d["id"].startswith("st-")]  # 조문만 따로 검색 (--statute-k)
            self.statutes[subj] = (st, SparseBM25([tokens[d["id"]] for d in st]))

    def search(self, query, subject, k, statutes=False):
        docs, bm25 = (self.statutes if statutes else self.by_subject)[subject]
        scores = bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]  # 동점은 앞 문서 우선 (기존 sorted와 같은 순서)
        return [docs[i] for i in top if scores[i] > 0]  # 겹치는 단어가 없는 문서는 순서만 앞일 뿐 무관
