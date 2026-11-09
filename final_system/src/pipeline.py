"""검색 파이프라인: 쿼리 구성 → (BM25, dense 여러 개) → RRF 융합 → (리랭커) → 상위 k.

쿼리 구성 옵션
  per_option  문제 전체 + 지문 ①~⑤ 각각을 쿼리로 (지문마다 쟁점이 다름)
  expansion   LLM이 쓴 '쟁점·법리' 설명을 쿼리로 추가 (Bar Exam QA 논문의 legal reasoning expansion)
  cite        문제에 '민법 제110조'처럼 명시된 조문은 검색과 무관하게 바로 첨부
  exp_cite    쿼리 확장문(LLM이 쓴 쟁점·적용 법조문)에 나온 조문을 바로 첨부 (최대 EXP_CITE_MAX개)
  statute_k   조문만 따로 검색해 슬롯 보장: 문제·확장 쿼리마다 statute_k개, 지문마다 1개
              (판례가 조문보다 12배 많아 일반 검색으로는 조문 비중이 6.8%에 그쳤음)

리랭커
  rerank_pool=0  쿼리마다 후보 cand개를 리랭크 (지문별 검색이면 문제당 7쿼리 × 50 = 350쌍 → Qwen3-4B는 T4로 10시간+)
  rerank_pool=N  문제당 1회: 쿼리별 상위 2k개를 모은 후보(약 25개)를 문제 전체 기준으로 점수 매겨 상위 N개만 남김
  item_reranker  지문별 쿼리만 RRF 상위 item_cand개를 (지문, 문서) 쌍으로 다시 정렬 (문제·확장 쿼리는 RRF 그대로).
                 점수 함수가 있는 객체를 넘긴다 (run.py --item-reranker). 원문 문서 상위 4위 진입률: RRF 62% → EVE 2048토큰 90%
"""
import re

from retrieve import BM25Retriever, option_items

RRF_K = 60

LAWS = ["헌법재판소법", "행정기본법", "형사소송법", "민사소송법", "헌법", "형법", "민법", "상법"]
CITE = re.compile(rf"({'|'.join(LAWS)})\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
EXP_CITE_MAX = 6


def rrf(ranked_lists, n):
    score, docs = {}, {}
    for ranked in ranked_lists:
        for rank, d in enumerate(ranked):
            score[d["id"]] = score.get(d["id"], 0) + 1 / (RRF_K + rank + 1)
            docs[d["id"]] = d
    return [docs[i] for i in sorted(score, key=lambda i: -score[i])[:n]]


class Pipeline:
    def __init__(self, corpus, retrievers=("bm25",), reranker=None, cand=50, k=5,
                 per_option=False, k_option=None, cite=False, exp_cite=False, statute_k=0, rerank_pool=0,
                 item_reranker=None, item_cand=30):
        self.retrievers = []
        for name in retrievers:
            if name == "bm25":
                self.retrievers.append(BM25Retriever(corpus))
            else:
                from dense import DenseRetriever
                self.retrievers.append(DenseRetriever(name, corpus))
        self.reranker = None
        if reranker:
            from rerank import load_reranker
            self.reranker = load_reranker(reranker)
        self.cand, self.k, self.per_option, self.cite = cand, k, per_option, cite
        self.exp_cite, self.statute_k, self.rerank_pool = exp_cite, statute_k, rerank_pool
        self.item_reranker, self.item_cand = item_reranker, item_cand
        self.k_option = k_option or max(1, k // 2)
        self.by_id = {d["id"]: d for d in corpus}

    def _search_all(self, queries, subject, statutes=False):
        """검색기별로 모든 쿼리를 한 번에 검색 (dense는 쿼리 임베딩을 배치로 — CPU에서 특히 빠름)."""
        per_retriever = []
        for r in self.retrievers:
            if hasattr(r, "search_batch"):
                per_retriever.append(r.search_batch(queries, subject, self.cand, statutes))
            else:
                per_retriever.append([r.search(q, subject, self.cand, statutes) for q in queries])
        return list(zip(*per_retriever))  # 쿼리별 (검색기1 결과, 검색기2 결과, ...)

    def _fuse_rerank(self, query, lists, k, item=False):
        fused = lists[0] if len(lists) == 1 else rrf(lists, self.cand)
        if self.reranker:
            s = self.reranker.scores(query, fused)
            fused = [d for _, d in sorted(zip(s, fused), key=lambda x: -x[0])]
        elif item and self.item_reranker:  # 지문별 쿼리만
            fused = fused[:self.item_cand]
            s = self.item_reranker.scores(query, fused)
            fused = [d for _, d in sorted(zip(s, fused), key=lambda x: -x[0])]
        return fused[:k]

    def cited_articles(self, text, limit=None):
        out = []
        for law, art, sub in CITE.findall(text):
            key = f"st-{law}-제{art}조" + (f"의{sub}" if sub else "")
            if key in self.by_id and self.by_id[key] not in out:  # 코퍼스에 없는 조문(환각)은 자동으로 빠진다
                out.append(self.by_id[key])
        return out[:limit]

    def queries_for(self, question, expansion=None):
        """반환: [(쿼리, 문서 수, 태그)]. 태그는 문서가 어느 쿼리로 찾아졌는지 프롬프트에 표시할 때 쓴다."""
        queries = [(question, self.k, "문제")]
        if expansion:
            queries.append((expansion, self.k, "쟁점"))
        if self.per_option:
            queries += [(o, self.k_option, lab) for lab, o in option_items(question)]
        return queries

    def prefetch(self, items):
        """[(question, expansion), ...]의 모든 쿼리를 dense 검색기별로 미리 배치 임베딩 (캐시됨)."""
        texts = [q for question, exp in items for q, _, _ in self.queries_for(question, exp)]
        for r in self.retrievers:
            if hasattr(r, "prefetch"):
                r.prefetch(texts)

    def item_candidates(self, question, subject, depth):
        """지문별 검색 순위 상위 depth개. 반환: {라벨: [문서(_for=[라벨])]} — --recheck에서 근거 없는 지문의 추가 자료 후보"""
        items = option_items(question)
        results = self._search_all([q for _, q in items], subject)
        return {lab: [{**d, "_for": [lab]} for d in (lists[0] if len(lists) == 1 else rrf(lists, self.cand))[:depth]]
                for (lab, _), lists in zip(items, results)}

    def retrieve(self, question, subject, expansion=None):
        """반환: 문서 사본 리스트. 각 문서의 '_for'에 그 문서를 찾은 쿼리 태그('문제', '쟁점', 'ㄱ', '③', '명시조문')를 단다.
        이미 앞 쿼리에서 뽑힌 문서도 태그는 추가한다 (선택되는 문서는 태그가 없던 때와 같다)."""
        queries = self.queries_for(question, expansion)
        out = {}

        def add(d, tag):
            doc = out.setdefault(d["id"], {**d, "_for": []})
            if tag not in doc["_for"]:
                doc["_for"].append(tag)

        if self.cite:
            for d in self.cited_articles(question):
                add(d, "명시조문")
        results = self._search_all([q for q, _, _ in queries], subject)
        if self.reranker and self.rerank_pool:
            pool = {}  # id → (문서, 그 문서를 찾은 쿼리 태그들)
            for (q, k, tag), lists in zip(queries, results):
                fused = lists[0] if len(lists) == 1 else rrf(lists, self.cand)
                for d in fused[:2 * k]:
                    pool.setdefault(d["id"], (d, []))[1].append(tag)
            docs = [d for d, _ in pool.values()]
            ranked = sorted(zip(self.reranker.scores(question, docs), docs), key=lambda x: -x[0])
            for _, d in ranked[:self.rerank_pool]:
                for tag in pool[d["id"]][1]:
                    add(d, tag)
        else:
            for (q, k, tag), lists in zip(queries, results):
                for d in self._fuse_rerank(q, list(lists), k, item=tag not in ("문제", "쟁점")):
                    add(d, tag)
        if self.exp_cite and expansion:
            for d in self.cited_articles(expansion, EXP_CITE_MAX):
                add(d, "쟁점")
        if self.statute_k:
            # 같은 쿼리로 조문만 다시 검색. 이미 첨부된 조문은 태그만 붙고 슬롯을 차지하지 않는다
            st_k = [self.statute_k if tag in ("문제", "쟁점") else 1 for _, _, tag in queries]
            st_results = self._search_all([q for q, _, _ in queries], subject, statutes=True)
            for (q, _, tag), n, lists in zip(queries, st_k, st_results):
                added = 0
                for d in (lists[0] if len(lists) == 1 else rrf(lists, self.cand)):
                    if added == n:
                        break
                    added += d["id"] not in out
                    add(d, tag)
        return list(out.values())
