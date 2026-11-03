"""Baseline runs for the bar exam task.

B0: question only (closed book).
B1: subject-routed dense retrieval over 판결요지/결정요지 and statute articles.

    python baseline.py index
    python baseline.py run --mode b0 --years 2024 2025 2026
    python baseline.py run --mode b1 --years 2024 2025 2026
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).parent
DATA = ROOT / "data"
INDEXES = ROOT / "indexes"
RUNS = ROOT / "runs"

MODEL = "qwen/qwen3.7-flash"
EMBEDDERS = {
    "kanana": {
        "name": "kakaocorp/kanana-2-3b-embedding",
        "load": {
            "revision": "2c85dbe61af8ff033d2c9d46a686c665153069aa",
            "trust_remote_code": True,
            "model_kwargs": {"dtype": "bfloat16"},
        },
        "query": {},
    },
    "arctic_ko": {
        "name": "dragonkue/snowflake-arctic-embed-l-v2.0-ko",
        "load": {},
        "query": {"prompt_name": "query"},
    },
}
RERANKERS = {
    "qwen4b": {
        "name": "Qwen/Qwen3-Reranker-4B",
        "load": {
            "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
            "max_length": 2048,
            "model_kwargs": {"dtype": "bfloat16"},
        },
        "batch_size": 8,
    },
    "eve": {
        "name": "ysmeta/EVE-Rerank-1.0-Legal",
        "load": {
            "revision": "bcfdef2c7de2538953f800fdb6543f1cbf20dc9b",
            "max_length": 512,
        },
        "batch_size": 64,
    },
}
SEED = 42
MAX_TOKENS = 16000
TOP_K = 10
RRF_K = 60
BM25_DEPTH = 100
MAX_DOC_CHARS = 3000
BM25_TAGS = ("NNG", "NNP", "NR", "SN", "SL", "SH", "VV", "VA", "XR")
LEGAL_TOKEN = re.compile(r"제\d+조(?:의\d+)?|\d{2,4}(?:헌[가-힣]{1,2}|[가-힣]{1,3})\d+")

STATUTES = {
    "공법": ["헌법", "헌법재판소법", "행정기본법"],
    "형사법": ["형법", "형사소송법"],
    "민사법": ["민법", "민사소송법"],
}
COURT_SHEETS = {"공법": ["행정"], "형사법": ["형사"], "민사법": ["민사", "가사"]}

CLOSED_PROMPT = """다음은 대한민국 변호사시험 선택형 문제입니다. 문제를 풀고, 응답의 마지막 줄에 "정답: 번호" 형식으로 ①~⑤에 해당하는 숫자 하나만 적으세요.

{question}"""

RAG_PROMPT = """다음은 대한민국 변호사시험 선택형 문제와, 검색된 법률 조문 및 판례입니다. 참고 자료가 도움이 되면 활용하되, 관련이 없으면 무시하세요. 문제를 풀고, 응답의 마지막 줄에 "정답: 번호" 형식으로 ①~⑤에 해당하는 숫자 하나만 적으세요.

[참고 자료]
{context}

[문제]
{question}"""


def load_exam(years):
    df = pd.read_excel(DATA / "bar_exam.xlsx")
    items = []
    for _, row in df.iterrows():
        for year in years:
            items.append({
                "id": f"{year}-{row['S']}-{int(row['Q']):02d}",
                "year": year,
                "subject": row["S"],
                "question": row[f"{year}q"],
                "gold": str(row[f"{year}a"]).strip(),
            })
    return items


def statute_docs(subject):
    docs = []
    for law in STATUTES[subject]:
        text = (DATA / "statutes_x" / f"{law}.md").read_text(encoding="utf-8")
        parts = re.split(r"(?m)^(?=\*\*제\d+조)", text)
        for part in parts[1:]:
            # Heading lines for the next chapter trail the article, so cut them.
            body = re.split(r"(?m)^#+ ", part)[0].strip()
            title = body.split("\n")[0].strip("* ")
            docs.append({
                "doc_id": f"{law} {title}",
                "kind": "statute",
                "text": f"{law} {body}",
            })
    return docs


def case_docs(subject):
    docs = []
    for sheet in COURT_SHEETS[subject]:
        df = pd.read_excel(DATA / "general_court.xlsx", sheet_name=sheet,
                           usecols=["판결번호", "판결요지"])
        df = df.dropna().drop_duplicates("판결번호")
        docs += [{"doc_id": r.판결번호, "kind": "case", "text": r.판결요지}
                 for r in df.itertuples()]
    if subject == "공법":
        df = pd.read_excel(DATA / "const_court.xlsx", usecols=["판결번호", "결정요지"])
        df = df.dropna().drop_duplicates("판결번호")
        docs += [{"doc_id": r.판결번호, "kind": "case", "text": r.결정요지}
                 for r in df.itertuples()]
    return docs


def load_embedder(key):
    from sentence_transformers import SentenceTransformer
    spec = EMBEDDERS[key]
    model = SentenceTransformer(spec["name"], device="cuda", **spec["load"])
    model.max_seq_length = 1024
    return model


def encode(model, texts, **kwargs):
    vectors = model.encode(texts, normalize_embeddings=True, **kwargs).astype(np.float32)
    # bfloat16 output is only approximately unit length, so normalize again.
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_index(key):
    model = load_embedder(key)
    index = INDEXES / key
    index.mkdir(parents=True, exist_ok=True)
    for subject in STATUTES:
        docs = statute_docs(subject) + case_docs(subject)
        started = time.time()
        vectors = encode(model, [d["text"] for d in docs], batch_size=16,
                         show_progress_bar=True)
        np.save(index / f"{subject}.npy", vectors)
        with open(index / f"{subject}.jsonl", "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        kinds = pd.Series([d["kind"] for d in docs]).value_counts().to_dict()
        print(subject, kinds, vectors.shape, f"{time.time() - started:.0f}s", flush=True)


def load_reranker(key):
    from sentence_transformers import CrossEncoder
    spec = RERANKERS[key]
    return CrossEncoder(spec["name"], device="cuda", **spec["load"])


def bm25_tokens(kiwi, text):
    # Article and case numbers are kept whole because the tagger splits them apart.
    tokens = LEGAL_TOKEN.findall(text)
    tokens += [t.form.lower() for t in kiwi.tokenize(text) if t.tag in BM25_TAGS]
    return tokens


def load_bm25(subject, docs, kiwi):
    """BM25 over case headnotes only, since statute retrieval did better without BM25."""
    import bm25s
    path = INDEXES / "bm25" / f"{subject}.json"
    case_ids = [i for i, d in enumerate(docs) if d["kind"] == "case"]
    if path.exists():
        corpus = json.loads(path.read_text(encoding="utf-8"))
    else:
        corpus = [bm25_tokens(kiwi, docs[i]["text"]) for i in case_ids]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    bm25 = bm25s.BM25()
    bm25.index(corpus, show_progress=False)
    return bm25, np.array(case_ids)


def rrf_fuse(rankings, k=RRF_K):
    fused = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            fused[int(doc)] = fused.get(int(doc), 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])


def rerank_docs(model, spec, question, candidates):
    pairs = [(question, d["text"][:MAX_DOC_CHARS]) for d in candidates]
    scores = model.predict(pairs, batch_size=spec["batch_size"], show_progress_bar=False)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    return [{**candidates[i], "score": float(scores[i])} for i in order]


def retrieve_all(items, k, key, retrieval="dense", reranker=None, candidates=50):
    model = load_embedder(key)
    index = INDEXES / key
    cross_encoder = load_reranker(reranker) if reranker else None
    pool = candidates if reranker else k
    kiwi = None
    if retrieval == "hybrid":
        from kiwipiepy import Kiwi
        kiwi = Kiwi()
    for subject in STATUTES:
        subset = [it for it in items if it["subject"] == subject]
        if not subset:
            continue
        vectors = np.load(index / f"{subject}.npy")
        with open(index / f"{subject}.jsonl", encoding="utf-8") as f:
            docs = [json.loads(line) for line in f]
        queries = encode(model, [it["question"] for it in subset],
                         batch_size=16, **EMBEDDERS[key]["query"])
        scores = queries @ vectors.T
        bm25, case_ids = load_bm25(subject, docs, kiwi) if retrieval == "hybrid" else (None, None)
        for it, row in zip(subset, scores):
            if retrieval == "hybrid":
                dense = np.argsort(-row)[:BM25_DEPTH]
                hits, _ = bm25.retrieve([bm25_tokens(kiwi, it["question"])], k=BM25_DEPTH,
                                        show_progress=False)
                ranked = rrf_fuse([dense, case_ids[hits[0]]])[:pool]
            else:
                ranked = [(int(i), float(row[i])) for i in np.argsort(-row)[:pool]]
            found = [{**docs[i], "score": score} for i, score in ranked]
            if cross_encoder:
                found = rerank_docs(cross_encoder, RERANKERS[reranker], it["question"], found)[:k]
            it["retrieved"] = found


def format_context(retrieved):
    return "\n\n".join(f"<{i}> {d['doc_id']}\n{d['text'][:MAX_DOC_CHARS]}"
                       for i, d in enumerate(retrieved, 1))


def parse_answer(content):
    matches = re.findall(r"정답\s*[:：]?\s*\**\s*([1-5①②③④⑤])", content or "")
    if not matches:
        return None
    return str("①②③④⑤".index(matches[-1]) + 1) if matches[-1] in "①②③④⑤" else matches[-1]


def complete(client, prompt):
    body = {
        "model": MODEL,
        "seed": SEED,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
        "usage": {"include": True},
    }
    for attempt in range(6):
        try:
            r = client.post("/chat/completions", json=body)
            data = r.json()
            # A provider failure mid-generation still returns 200, with finish_reason "error".
            if (r.status_code == 200 and data.get("choices")
                    and data["choices"][0].get("finish_reason") != "error"):
                return data
            error = data
            with open(RUNS / "api_errors.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "status": r.status_code,
                    "error": data.get("error") or data["choices"][0].get("error"),
                    "native_finish_reason": (data.get("choices") or [{}])[0].get("native_finish_reason"),
                    "prompt_head": prompt[:80],
                }, ensure_ascii=False) + "\n")
        except (httpx.HTTPError, ValueError) as e:
            error = repr(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"completion failed: {str(error)[:300]}")


def run(mode, years, limit, workers, key, tag, retrieval="dense", reranker=None, candidates=50):
    load_dotenv(ROOT / ".env")
    items = load_exam(years)
    if limit:
        items = items[:limit]
    RUNS.mkdir(exist_ok=True)
    name = mode if mode == "b0" else f"{mode}_{key}"
    if retrieval != "dense":
        name += f"_{retrieval}"
    if reranker:
        name += f"_{reranker}{candidates}"
    if tag:
        name += f"_{tag}"
    path = RUNS / f"{name}_{'_'.join(map(str, years))}.jsonl"
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [it for it in items if it["id"] not in done]
    if mode == "b1" and todo:
        retrieve_all(todo, TOP_K, key, retrieval, reranker, candidates)

    client = httpx.Client(
        base_url="https://openrouter.ai/api/v1",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        timeout=600,
    )
    lock = threading.Lock()

    def solve(it):
        if mode == "b0":
            prompt = CLOSED_PROMPT.format(question=it["question"])
        else:
            prompt = RAG_PROMPT.format(context=format_context(it["retrieved"]),
                                       question=it["question"])
        # A response without an answer is a failed call, not a wrong answer, so it is never saved.
        for _ in range(3):
            data = complete(client, prompt)
            choice = data["choices"][0]
            message = choice["message"]
            pred = parse_answer(message.get("content"))
            if pred:
                break
        else:
            raise RuntimeError(f"{it['id']}: no parseable answer, "
                               f"finish_reason={choice.get('finish_reason')}")
        record = {
            **{k: it[k] for k in ("id", "year", "subject", "gold")},
            "pred": pred,
            "content": message.get("content"),
            "reasoning": message.get("reasoning"),
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"),
            "retrieved": it.get("retrieved"),
        }
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    failures = []
    with cf.ThreadPoolExecutor(workers) as pool:
        for future in cf.as_completed([pool.submit(solve, it) for it in todo]):
            if future.exception():
                failures.append(str(future.exception()))
    report(path)
    if failures:
        print(f"UNFINISHED {len(failures)} questions, rerun to resume:", *failures, sep="\n")
        raise SystemExit(1)


def report(path):
    with open(path, encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(line) for line in f])
    df["correct"] = df["pred"] == df["gold"]
    df["cost"] = df["usage"].map(lambda u: u.get("cost", 0))
    df["prompt"] = df["usage"].map(lambda u: u["prompt_tokens"])
    df["completion"] = df["usage"].map(lambda u: u["completion_tokens"])
    print(f"{path.name}: n={len(df)} accuracy={df['correct'].mean():.4f} "
          f"unparsed={df['pred'].isna().sum()} "
          f"not_stop={(df['finish_reason'] != 'stop').sum()} "
          f"cost=${df['cost'].sum():.4f} "
          f"avg_prompt={df['prompt'].mean():.0f} avg_completion={df['completion'].mean():.0f}")
    print(df.groupby("subject", sort=False)["correct"].agg(["mean", "sum", "count"]).round(4))
    print(df.groupby("year")["correct"].agg(["mean", "sum", "count"]).round(4))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index")
    p.add_argument("--embedder", choices=EMBEDDERS, default="arctic_ko")
    p = sub.add_parser("run")
    p.add_argument("--mode", choices=["b0", "b1"], required=True)
    p.add_argument("--embedder", choices=EMBEDDERS, default="arctic_ko")
    p.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tag", default="", help="separates repeat runs of the same setting")
    p.add_argument("--retrieval", choices=["dense", "hybrid"], default="dense")
    p.add_argument("--reranker", choices=RERANKERS, default=None)
    p.add_argument("--candidates", type=int, default=50)
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.embedder)
    else:
        run(args.mode, args.years, args.limit, args.workers, args.embedder, args.tag,
            args.retrieval, args.reranker, args.candidates)


if __name__ == "__main__":
    main()
