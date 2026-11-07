"""Suhee's variants on top of baseline.py.

Differences from B1:
  * statement-level retrieval: the question is split into stem / facts / statements (ㄱ~ㅁ, ①~⑤)
    and every statement is its own query; results are merged round-robin so each statement
    gets evidence (B1 embeds the whole 700-char question once).
  * separate statute index with a fixed quota (B1 mixes statutes into one index -> ~3% statutes).
  * citation router: 「민법」 제126조 style references are looked up directly.
  * 판결요지 split into [n] issue chunks (with the matching 판시사항 as header), year metadata.
  * per-statement O/X line in the answer -> code-combined prediction logged next to the model's.

    python suhee_rag.py build --embedder arctic_ko
    python suhee_rag.py run --embedder arctic_ko --years 2024 2025 2026 [--hybrid] [--k-case 12] ...
    python suhee_rag.py report runs/<file>.jsonl
    python suhee_rag.py compare runs/<a>.jsonl runs/<b>.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import baseline as B

ROOT = Path(__file__).parent
DATA = ROOT / "data"
INDEXES = ROOT / "indexes"
RUNS = ROOT / "runs"

B.EMBEDDERS.update({
    "bge_m3": {"name": "BAAI/bge-m3", "load": {}, "query": {}},
    "kure": {"name": "nlpai-lab/KURE-v1", "load": {}, "query": {}},
    "qwen3emb": {
        "name": "Qwen/Qwen3-Embedding-0.6B",
        "load": {"model_kwargs": {"dtype": "bfloat16"}},
        "query": {"prompt_name": "query"},
    },
    "qwen3emb4b": {
        "name": "Qwen/Qwen3-Embedding-4B",
        "load": {"model_kwargs": {"dtype": "bfloat16"}},
        "query": {"prompt_name": "query"},
    },
})
B.RERANKERS["qwen8b"] = {
    "name": "Qwen/Qwen3-Reranker-8B",
    "load": {"max_length": 2048, "model_kwargs": {"dtype": "bfloat16"}},
    "batch_size": 8,
}
B.RERANKERS["qwen06b"] = {
    "name": "Qwen/Qwen3-Reranker-0.6B",
    "load": {"max_length": 2048, "model_kwargs": {"dtype": "bfloat16"}},
    "batch_size": 16,
}
STATUTES = {
    "공법": ["헌법", "헌법재판소법", "행정기본법"],
    "형사법": ["형법", "형사소송법"],
    "민사법": ["민법", "민사소송법", "상법"],   # 상법 is ~20 of the 70 민사법 questions
}
COURT_SHEETS = B.COURT_SHEETS
CIRC = "①②③④⑤"
BOX = "ㄱㄴㄷㄹㅁㅂㅅㅇ"
LAW_NAMES = sorted({l for ls in STATUTES.values() for l in ls}, key=len, reverse=True)
CITE = re.compile(r"(?:「|｢)?(" + "|".join(LAW_NAMES) + r")(?:」|｣)?\s*(?:상|의)?\s*((?:제\s?\d+\s?조(?:의\s?\d+)?(?:\s?제\s?\d+\s?항)?(?:\s?제\s?\d+\s?호)?[,、·\s]*(?:및|과|와|내지|부터|까지)?\s*)+)")
ARTICLE = re.compile(r"제\s?(\d+)\s?조(?:의\s?(\d+))?")
MAX_CHUNK_CHARS = 1500

# ----------------------------------------------------------------------------- corpus

def statute_docs(law):
    """One doc per article, with 편/장/절 breadcrumb."""
    text = (DATA / "statutes_x" / f"{law}.md").read_text(encoding="utf-8")
    crumbs, docs, cur = {}, [], None
    for line in text.split("\n"):
        h = re.match(r"^(#{2,5}) (.*)", line)
        if h:
            level = len(h.group(1))
            crumbs = {k: v for k, v in crumbs.items() if k < level}
            crumbs[level] = h.group(2).strip()
            continue
        a = re.match(r"^\*\*(제\s?\d+조(?:의\d+)?)\s*(?:\((.*?)\))?\*\*", line)
        if a:
            num = a.group(1).replace(" ", "")
            m = ARTICLE.match(num)
            cur = {"doc_id": f"{law} {num}" + (f"({a.group(2)})" if a.group(2) else ""),
                   "kind": "statute", "law": law,
                   "art": (int(m.group(1)), int(m.group(2) or 0)),
                   "crumb": " > ".join(crumbs[k] for k in sorted(crumbs)),
                   "body": []}
            docs.append(cur)
            continue
        if cur is not None and line.strip():
            cur["body"].append(line.strip())
    out = []
    for d in docs:
        body = "\n".join(d["body"])
        if not body or "삭제" == body.strip():
            continue
        d["text"] = f"{d['doc_id']} [{d['crumb']}]\n{body}"
        del d["body"]
        out.append(d)
    return out


def split_numbered(text):
    """'[1] ... [2] ...' -> ['...', '...']; else [text]."""
    text = str(text).strip()
    parts = re.split(r"\s*\[(\d{1,2})\]\s*", text)
    if len(parts) >= 5:                      # ['', '1', body1, '2', body2, ...]
        nums = parts[1::2]
        if nums == [str(i) for i in range(1, len(nums) + 1)]:
            return [p.strip() for p in parts[2::2]]
    return [text]


def case_docs(subject):
    docs = []
    frames = []
    for sheet in COURT_SHEETS[subject]:
        df = pd.read_excel(DATA / "general_court.xlsx", sheet_name=sheet,
                           usecols=["판결번호", "판시사항", "판결요지"])
        frames.append(df.rename(columns={"판결요지": "요지"}))
    if subject == "공법":
        df = pd.read_excel(DATA / "const_court.xlsx", usecols=["판결번호", "판시사항", "결정요지"])
        frames.append(df.rename(columns={"결정요지": "요지"}))
    df = pd.concat(frames).dropna(subset=["요지"]).drop_duplicates("판결번호")
    for r in df.itertuples():
        year = re.search(r"(\d{4})\.", str(r.판결번호))
        year = int(year.group(1)) if year else 0
        heads = split_numbered(r.판시사항) if isinstance(r.판시사항, str) else []
        bodies = split_numbered(r.요지)
        if len(heads) != len(bodies):
            heads = [None] * len(bodies)
        for i, (h, body) in enumerate(zip(heads, bodies), 1):
            tag = f" [{i}]" if len(bodies) > 1 else ""
            text = (f"{h}\n{body}" if h else body)[:MAX_CHUNK_CHARS]
            docs.append({"doc_id": f"{r.판결번호}{tag}", "kind": "case", "year": year,
                         "text": f"{r.판결번호}{tag}\n{text}"})
    return docs


def build(key, device):
    model = B.load_embedder(key)
    index = INDEXES / f"suhee_{key}"
    index.mkdir(parents=True, exist_ok=True)
    for subject in STATUTES:
        for kind, docs in [("statute", sum((statute_docs(l) for l in STATUTES[subject]), [])),
                           ("case", case_docs(subject))]:
            started = time.time()
            vectors = B.encode(model, [d["text"] for d in docs], batch_size=32, show_progress_bar=True)
            np.save(index / f"{subject}_{kind}.npy", vectors)
            with open(index / f"{subject}_{kind}.jsonl", "w", encoding="utf-8") as f:
                for d in docs:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            print(subject, kind, len(docs), vectors.shape, f"{time.time() - started:.0f}s", flush=True)


def load_index(key, subject, kind):
    index = INDEXES / f"suhee_{key}"
    vectors = np.load(index / f"{subject}_{kind}.npy")
    with open(index / f"{subject}_{kind}.jsonl", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    return vectors, docs

# ----------------------------------------------------------------------------- question parsing

def is_combo(t):
    """Choice text that only combines statements (ㄱ, ㄷ / ㄱ(○) ㄴ(×) / 2개) is not a statement."""
    return bool(re.fullmatch(r"[ㄱ-ㅎ○×OX0-9개,.()\-–—·、\s]*", t.strip()))


def decompose(q):
    lines = [l.rstrip() for l in str(q).split("\n")]
    stem, facts, box, choices, mode = lines[0].strip(), [], {}, {}, "facts"
    for raw in lines[1:]:
        s = raw.strip()
        if not s:
            continue
        m = re.match(r"^([ㄱ-ㅎ])\s*[.．]\s*(.*)", s)
        if m and m.group(1) in BOX:
            box[m.group(1)] = m.group(2).strip()
            mode = "box"
            continue
        if s[0] in CIRC:
            for p in re.split(r"(?=[①②③④⑤])", s):
                p = p.strip()
                if p and p[0] in CIRC:
                    choices[p[0]] = p[1:].strip()
            mode = "choice"
            continue
        if mode == "facts":
            facts.append(s)
        elif mode == "box" and box:
            box[next(reversed(box))] += " " + s
        elif mode == "choice" and choices:
            choices[next(reversed(choices))] += " " + s
    statements = dict(box)
    for k, v in choices.items():
        if not is_combo(v):
            statements[k] = v
    return {"stem": stem, "facts": " ".join(facts), "statements": statements, "choices": choices}


def negative_stem(stem):
    return bool(re.search(r"옳지 않은|틀린|부합하지 않는|합치되지 않는|아닌 것|없는 것", stem))


def cited_articles(text, subject):
    """[(law, (num, sub))] for every 「법」 제N조 reference; bare 제N조 inherits the last law named."""
    found, last_law = [], None
    for m in re.finditer(r"(?:「|｢)?(" + "|".join(LAW_NAMES) + r")(?:」|｣)?|제\s?(\d+)\s?조(?:의\s?(\d+))?", text):
        if m.group(1):
            last_law = m.group(1)
        elif last_law in STATUTES[subject]:
            found.append((last_law, (int(m.group(2)), int(m.group(3) or 0))))
    return list(dict.fromkeys(found))

# ----------------------------------------------------------------------------- retrieval

def round_robin(rankings, n, exclude=()):
    """Interleave per-statement rankings: best of each, then second best, ... (deduped)."""
    out, seen = [], set(exclude)
    depth = max((len(r) for r in rankings), default=0)
    for d in range(depth):
        for tag, r in rankings.items() if isinstance(rankings, dict) else enumerate(rankings):
            if d < len(r) and r[d] not in seen:
                seen.add(r[d]); out.append((r[d], tag))
                if len(out) >= n:
                    return out
    return out


def retrieve_all(items, args):
    model = B.load_embedder(args.embedder)
    reranker = B.load_reranker(args.reranker) if args.reranker else None
    kiwi = None
    if args.hybrid or args.bm25_only:
        from kiwipiepy import Kiwi
        kiwi = Kiwi()
    for subject in STATUTES:
        subset = [it for it in items if it["subject"] == subject]
        if not subset:
            continue
        cvec, cdocs = load_index(args.embedder, subject, "case")
        svec, sdocs = load_index(args.embedder, subject, "statute")
        art_index = {(d["law"], tuple(d["art"])): i for i, d in enumerate(sdocs)}
        if args.recency:
            years = np.array([d.get("year", 0) for d in cdocs])
            boost = np.where(years >= 2020, args.recency, 0.0).astype(np.float32)
        bm25 = None
        if args.hybrid or args.bm25_only:
            bm25, _ = load_bm25(args.embedder, subject, cdocs, kiwi)
        for it in subset:
            parsed = decompose(it["question"])
            it["parsed"] = parsed
            topic = (parsed["stem"] + " " + parsed["facts"]).strip()
            tags = [] if args.whole_question else list(parsed["statements"])
            if args.whole_question:
                topic = it["question"]
            texts = [topic] + [parsed["statements"][t] for t in tags]
            if args.facts and parsed["facts"]:
                texts = [topic] + [parsed["facts"] + " " + parsed["statements"][t] for t in tags]
            qv = B.encode(model, texts, batch_size=16, **B.EMBEDDERS[args.embedder]["query"])
            cs = qv @ cvec.T
            if args.recency:
                cs = cs + boost
            ss = qv @ svec.T
            rankings = {}
            rng = np.random.default_rng(hash(it["id"]) % (2 ** 32))
            for qi, tag in enumerate(["topic"] + tags):
                dense = np.argsort(-cs[qi])[:args.depth]
                if args.random:
                    rankings[tag] = [int(i) for i in rng.choice(len(cdocs), args.depth, replace=False)]
                elif bm25 is not None and args.bm25_only:
                    hits, _ = bm25.retrieve([B.bm25_tokens(kiwi, texts[qi])], k=args.depth, show_progress=False)
                    rankings[tag] = [int(i) for i in hits[0]]
                elif bm25 is not None:
                    hits, _ = bm25.retrieve([B.bm25_tokens(kiwi, texts[qi])], k=args.depth, show_progress=False)
                    fused = B.rrf_fuse([dense, hits[0]])[:args.depth]
                    rankings[tag] = [i for i, _ in fused]
                else:
                    rankings[tag] = [int(i) for i in dense]
            per = {t: rankings[t] for t in tags} or {"topic": rankings["topic"]}
            if reranker is not None:
                # rerank each statement's own candidate pool with (statement, chunk) pairs
                spec = B.RERANKERS[args.reranker]
                for qi, tag in enumerate(["topic"] + tags):
                    if tag not in per:
                        continue
                    pool = per[tag][:args.candidates]
                    pairs = [(texts[qi], cdocs[i]["text"][:B.MAX_DOC_CHARS]) for i in pool]
                    scores = reranker.predict(pairs, batch_size=spec["batch_size"], show_progress_bar=False)
                    order = np.argsort(-np.asarray(scores, dtype=np.float64))
                    per[tag] = [pool[j] for j in order]
            if tags and args.topic_k:
                per = {"topic": rankings["topic"][:args.topic_k], **per}
            cases = [] if args.no_cases else round_robin(per, args.k_case)
            # statutes: cited articles first, then dense per statement
            cited = []
            for law, art in ([] if args.no_cite else cited_articles(it["question"], subject)):
                if (law, art) in art_index:
                    cited.append((art_index[(law, art)], "인용"))
            srank = {t: [int(i) for i in np.argsort(-ss[qi])[:3]] for qi, t in enumerate(["topic"] + tags)}
            if tags:
                srank = {t: srank[t] for t in tags}
            statutes = cited[:args.k_statute] + round_robin(srank, max(0, args.k_statute - len(cited)),
                                                             exclude=[i for i, _ in cited])
            if args.no_statutes:
                statutes = []
            found = defaultdict(list)
            for i, tag in cases:
                found[("case", i)].append(tag)
            for i, tag in statutes:
                found[("statute", i)].append(tag)
            it["retrieved"] = [{**(cdocs if kind == "case" else sdocs)[i], "tags": tags_,
                                "score": float(cs[0][i] if kind == "case" else ss[0][i])}
                               for (kind, i), tags_ in found.items()]


def load_bm25(key, subject, docs, kiwi):
    import bm25s
    path = INDEXES / f"suhee_{key}" / f"bm25_{subject}.json"
    if path.exists():
        corpus = json.loads(path.read_text(encoding="utf-8"))
    else:
        corpus = [B.bm25_tokens(kiwi, d["text"]) for d in docs]
        path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    bm25 = bm25s.BM25()
    bm25.index(corpus, show_progress=False)
    return bm25, None

# ----------------------------------------------------------------------------- generation

PROMPT = """다음은 대한민국 변호사시험 선택형 문제와, 문제의 각 지문과 관련하여 검색된 판례 요지 및 법률 조문입니다.

풀이 지침:
1. 발문이 옳은 것을 묻는지, 옳지 않은 것을 묻는지 먼저 확인하세요.
2. 각 지문(ㄱ, ㄴ, … 또는 ①~⑤)을 하나씩 참고 자료와 대조하여 옳음(O) 또는 틀림(X)을 판단하세요. 참고 자료가 해당 지문과 무관하면 무시하고 판례·법령에 대한 지식으로 판단하세요.
3. 판단 결과를 조합하여 정답을 고르세요.

응답의 마지막 두 줄은 반드시 다음 형식으로 적으세요.
판단: ㄱ=O, ㄴ=X, ... (지문이 ①~⑤이면 ①=O, ②=X, ...)
정답: 번호

[참고 자료]
{context}

[문제]
{question}"""


def format_context(retrieved):
    cases = [d for d in retrieved if d["kind"] == "case"]
    statutes = [d for d in retrieved if d["kind"] == "statute"]
    out, n = [], 0
    for title, docs in [("판례", cases), ("법률 조문", statutes)]:
        if not docs:
            continue
        out.append(f"## {title}")
        for d in docs:
            n += 1
            tags = ", ".join(t for t in d["tags"] if t != "topic")
            out.append(f"<{n}> {d['doc_id']}" + (f" (관련 지문: {tags})" if tags else "") +
                       "\n" + d["text"].split("\n", 1)[-1][:B.MAX_DOC_CHARS])
    return "\n\n".join(out)


def parse_judgments(content):
    m = re.findall(r"판단\s*[:：]\s*(.+)", content or "")
    if not m:
        return {}
    return {k: v.upper() for k, v in re.findall(r"([ㄱ-ㅎ①-⑤])\s*[=:：]\s*([OXox○×])", m[-1])} | \
           {k: {"○": "O", "×": "X"}.get(v, v) for k, v in re.findall(r"([ㄱ-ㅎ①-⑤])\s*[=:：]\s*([○×])", m[-1])}


def combine(parsed, judg):
    """Code-combined answer from per-statement O/X; None when not decidable."""
    if not judg:
        return None
    neg = negative_stem(parsed["stem"])
    choices = parsed["choices"]
    if not choices:
        return None
    want = "X" if neg else "O"
    box = [k for k in parsed["statements"] if k in BOX]
    if box and all(is_combo(v) for v in choices.values()):
        # ○× combination choices like 'ㄱ(○) ㄴ(×) ㄷ(○)'
        if any(re.search(r"[○×OX]", v) for v in choices.values()):
            best, score = None, -1
            for c, v in choices.items():
                marks = dict(re.findall(r"([ㄱ-ㅎ])\s*[(（]?\s*([○×OX])", v))
                s = sum(1 for k, mk in marks.items() if judg.get(k) == {"○": "O", "×": "X"}.get(mk, mk))
                if s > score:
                    best, score = c, s
            return str(CIRC.index(best) + 1) if best else None
        if re.search(r"개수|몇 개", parsed["stem"]):
            n = sum(1 for k in box if judg.get(k) == want)
            for c, v in choices.items():
                if re.search(rf"\b{n}\s*개", v) or v.strip() == f"{n}개":
                    return str(CIRC.index(c) + 1)
            return None
        chosen = {k for k in box if judg.get(k) == want}
        best, score = None, -1
        for c, v in choices.items():
            combo = set(re.findall(r"[ㄱ-ㅎ]", v))
            s = len(chosen & combo) - len(chosen ^ combo)
            if s > score:
                best, score = c, s
        return str(CIRC.index(best) + 1) if best else None
    # single-choice question whose choices are statements
    marked = [c for c in choices if judg.get(c) == want]
    if len(marked) == 1:
        return str(CIRC.index(marked[0]) + 1)
    return None


def run(args):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import httpx
    items = B.load_exam(args.years)
    if args.limit:
        items = items[:args.limit]
    shard = ""
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        items = items[k::n]
        shard = f".s{k}"
    RUNS.mkdir(exist_ok=True)
    name = f"suhee_{args.embedder}_c{args.k_case}s{args.k_statute}"
    name += ("_hyb" if args.hybrid else "") + ("_rec" if args.recency else "") + ("_facts" if args.facts else "")
    for flag in ("whole_question", "no_statutes", "no_cases", "no_cite", "bm25_only", "random"):
        name += f"_{flag.replace('_', '')}" if getattr(args, flag) else ""
    name += (f"_rr{args.reranker}{args.candidates}" if args.reranker else "")
    name += (f"_r{args.reasoning}" if args.reasoning else "") + (f"_v{args.votes}" if args.votes > 1 else "")
    name += (f"_{args.tag}" if args.tag else "")
    path = RUNS / f"{name}_{'_'.join(map(str, args.years))}{shard}.jsonl"
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [it for it in items if it["id"] not in done]
    print(f"{path.name}: {len(todo)} to do", flush=True)
    if args.from_dryrun:
        import glob
        stored = {}
        for fn in sorted(glob.glob(args.from_dryrun)):
            with open(fn, encoding="utf-8") as f:
                stored.update({r["id"]: r for r in map(json.loads, f)})
        todo = [it for it in todo if it["id"] in stored]
        print(f"{len(stored)} stored prompts, {len(todo)} to send", flush=True)
        for it in todo:
            r = stored[it["id"]]
            it["parsed"], it["retrieved"], it["prompt"] = r["parsed"], r["retrieved"], r["prompt"]
    elif todo:
        retrieve_all(todo, args)
    if args.dry_run:
        out = RUNS / f"{name}_{'_'.join(map(str, args.years))}{shard}.dryrun.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for it in todo:
                ctx = format_context(it["retrieved"])
                f.write(json.dumps({"id": it["id"], "parsed": it["parsed"], "context_chars": len(ctx),
                                    "retrieved": [{k: d[k] for k in ("doc_id", "kind", "tags", "score")} for d in it["retrieved"]],
                                    "prompt": PROMPT.format(context=ctx, question=it["question"])}, ensure_ascii=False) + "\n")
        print("dry run written:", out)
        return
    client = httpx.Client(base_url="https://openrouter.ai/api/v1",
                          headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}, timeout=600)
    lock = threading.Lock()

    def solve(it):
        prompt = it.get("prompt") or PROMPT.format(context=format_context(it["retrieved"]), question=it["question"])
        if args.votes > 1:
            return solve_votes(it, prompt)
        for _ in range(3):
            data = complete(client, prompt, args.reasoning)
            choice = data["choices"][0]
            message = choice["message"]
            pred = B.parse_answer(message.get("content"))
            if pred:
                break
        else:
            raise RuntimeError(f"{it['id']}: no parseable answer, finish_reason={choice.get('finish_reason')}")
        judg = parse_judgments(message.get("content"))
        record = {**{k: it[k] for k in ("id", "year", "subject", "gold")}, "pred": pred,
                  "judgments": judg, "pred_code": combine(it["parsed"], judg),
                  "n_statements": len(it["parsed"]["statements"]),
                  "content": message.get("content"), "reasoning": message.get("reasoning"),
                  "finish_reason": choice.get("finish_reason"), "usage": data.get("usage"),
                  "retrieved": [{k: d.get(k) for k in ("doc_id", "kind", "tags", "score")} for d in it["retrieved"]]}
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def solve_votes(it, prompt):
        from collections import Counter
        preds, codes, usages, contents = [], [], [], []
        for seed in range(1, args.votes + 1):
            data = complete(client, prompt, args.reasoning, seed=seed, temperature=0.7)
            message = data["choices"][0]["message"]
            pred = B.parse_answer(message.get("content"))
            if not pred:
                continue
            judg = parse_judgments(message.get("content"))
            preds.append(pred); codes.append(combine(it["parsed"], judg) or pred)
            usages.append(data.get("usage") or {}); contents.append(message.get("content"))
        if not preds:
            raise RuntimeError(f"{it['id']}: no parseable answer in {args.votes} votes")
        usage = {k: sum(u.get(k, 0) for u in usages) for k in ("prompt_tokens", "completion_tokens", "cost")}
        record = {**{k: it[k] for k in ("id", "year", "subject", "gold")},
                  "pred": Counter(preds).most_common(1)[0][0], "pred_code": Counter(codes).most_common(1)[0][0],
                  "votes": preds, "votes_code": codes, "n_statements": len(it["parsed"]["statements"]),
                  "content": contents[0], "finish_reason": "stop", "usage": usage,
                  "retrieved": [{k: d.get(k) for k in ("doc_id", "kind", "tags", "score")} for d in it["retrieved"]]}
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    failures = []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for future in cf.as_completed([pool.submit(solve, it) for it in todo]):
            if future.exception():
                failures.append(str(future.exception()))
    report(path)
    if failures:
        print(f"UNFINISHED {len(failures)} questions, rerun to resume:", *failures, sep="\n")
        raise SystemExit(1)


def complete(client, prompt, reasoning, seed=B.SEED, temperature=0):
    body = {"model": B.MODEL, "seed": seed, "temperature": temperature, "max_tokens": B.MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}], "usage": {"include": True}}
    if reasoning == "off":
        body["reasoning"] = {"enabled": False}
    elif reasoning:
        body["reasoning"] = {"effort": reasoning}
    for attempt in range(6):
        try:
            r = client.post("/chat/completions", json=body)
            data = r.json()
            if r.status_code == 200 and data.get("choices") and data["choices"][0].get("finish_reason") != "error":
                return data
            error = data
            with open(RUNS / "api_errors.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"status": r.status_code, "error": data.get("error") or data["choices"][0].get("error"),
                                    "prompt_head": prompt[:80]}, ensure_ascii=False) + "\n")
        except Exception as e:
            error = repr(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"completion failed: {str(error)[:300]}")

# ----------------------------------------------------------------------------- reporting

def load_run(path):
    with open(path, encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(line) for line in f])
    df["correct"] = df["pred"] == df["gold"]
    if "pred_code" in df:
        df["correct_code"] = df["pred_code"].fillna(df["pred"]) == df["gold"]
    return df


def report(path):
    df = load_run(path)
    cost = df["usage"].map(lambda u: (u or {}).get("cost", 0)).sum()
    ptok = df["usage"].map(lambda u: (u or {}).get("prompt_tokens", 0)).mean()
    ctok = df["usage"].map(lambda u: (u or {}).get("completion_tokens", 0)).mean()
    line = f"{Path(path).name}: n={len(df)} accuracy={df['correct'].mean():.4f}"
    if "correct_code" in df:
        line += f" code_combined={df['correct_code'].mean():.4f}"
    print(line + f" not_stop={(df['finish_reason'] != 'stop').sum()} cost=${cost:.4f} avg_prompt={ptok:.0f} avg_completion={ctok:.0f}")
    cols = ["correct"] + (["correct_code"] if "correct_code" in df else [])
    print(df.groupby("subject", sort=False)[cols].mean().round(4).T.to_string())
    print(df.groupby("year")[cols].mean().round(4).T.to_string())


def compare(a, b):
    da, db = load_run(a).set_index("id"), load_run(b).set_index("id")
    ids = da.index.intersection(db.index)
    wa, wb = da.loc[ids, "correct"], db.loc[ids, "correct"]
    wins, losses = int((~wa & wb).sum()), int((wa & ~wb).sum())
    n = wins + losses
    p = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / 2 ** n * 2 if n else 1.0
    print(f"{Path(a).name} {wa.mean():.4f} -> {Path(b).name} {wb.mean():.4f} on n={len(ids)}: "
          f"b wins {wins} : loses {losses}, exact McNemar p={min(1.0, p):.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build"); p.add_argument("--embedder", default="arctic_ko"); p.add_argument("--device", default="cuda")
    p = sub.add_parser("run")
    p.add_argument("--embedder", default="arctic_ko")
    p.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--k-case", type=int, default=12)
    p.add_argument("--k-statute", type=int, default=4)
    p.add_argument("--topic-k", type=int, default=2, help="docs from the whole-question query")
    p.add_argument("--depth", type=int, default=50)
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--facts", action="store_true", help="prefix case facts to each statement query")
    p.add_argument("--recency", type=float, default=0.0, help="cosine boost for cases from 2020+")
    p.add_argument("--reasoning", default="", help="off | low | medium | high (default: provider default)")
    p.add_argument("--reranker", default="", help="qwen06b | qwen4b | eve: rerank each statement's case candidates")
    p.add_argument("--candidates", type=int, default=20, help="candidates per statement fed to the reranker")
    p.add_argument("--votes", type=int, default=1, help="self-consistency: k sampled answers, majority vote")
    p.add_argument("--whole-question", action="store_true", help="ablation: one query per question (no statement split)")
    p.add_argument("--no-statutes", action="store_true", help="ablation: cases only")
    p.add_argument("--no-cases", action="store_true", help="ablation: statutes only")
    p.add_argument("--no-cite", action="store_true", help="ablation: disable the 「법」 제N조 citation router")
    p.add_argument("--bm25-only", action="store_true", help="ablation: BM25 instead of dense for cases")
    p.add_argument("--random", action="store_true", help="negative control: random case chunks")
    p.add_argument("--tag", default="")
    p.add_argument("--dry-run", action="store_true", help="retrieve only; write prompts, no API calls")
    p.add_argument("--from-dryrun", default="", help="skip retrieval; send the prompts stored in these .dryrun.jsonl (glob)")
    p.add_argument("--shard", default="", help="k/n: handle every n-th question starting at k (parallel GPU jobs)")
    p = sub.add_parser("report"); p.add_argument("path")
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b")
    p = sub.add_parser("parse-check"); p.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.embedder, args.device)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "report":
        report(args.path)
    elif args.cmd == "compare":
        compare(args.a, args.b)
    elif args.cmd == "parse-check":
        parse_check(args.years)


def parse_check(years):
    items = B.load_exam(years)
    rows = []
    for it in items:
        p = decompose(it["question"])
        rows.append({"id": it["id"], "subject": it["subject"], "n_stmt": len(p["statements"]),
                     "n_choice": len(p["choices"]), "box": sum(k in BOX for k in p["statements"]),
                     "neg": negative_stem(p["stem"]), "cited": len(cited_articles(it["question"], it["subject"])),
                     "facts": len(p["facts"])})
    df = pd.DataFrame(rows)
    print(df.describe().round(2).to_string())
    print("n_stmt dist:", df.n_stmt.value_counts().sort_index().to_dict())
    print("n_choice dist:", df.n_choice.value_counts().sort_index().to_dict())
    print("questions with <3 statements:", df[df.n_stmt < 3].id.tolist()[:20])
    print("cited articles total:", df.cited.sum(), " questions with any:", (df.cited > 0).sum())
    for i in [0, 45, 150 + 41 - 1]:
        it = items[i]; p = decompose(it["question"])
        print("\n----", it["id"], "| neg:", negative_stem(p["stem"]), "| cited:", cited_articles(it["question"], it["subject"]))
        print("stem:", p["stem"][:100]); print("facts:", p["facts"][:150])
        for k, v in p["statements"].items(): print(f"  [{k}] {v[:90]}")
        print("choices:", {k: v[:30] for k, v in p["choices"].items()})


if __name__ == "__main__":
    main()
