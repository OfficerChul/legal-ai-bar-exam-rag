"""지문별 원문 문장 찾기 (LLM 호출 없음, CPU 몇 분).

변호사시험 지문은 판결요지·조문 문장을 거의 그대로 가져와 일부만 바꾼 것이 많다.
지문마다 BM25 상위 문서들을 문장 단위로 쪼개, 지문과 글자 2-gram이 가장 많이 겹치는 원문 문장을 찾아 저장한다.
run.py --rematch-from 이 이 파일을 읽어 '원문 vs 지문'의 달라진 표현을 프롬프트에 보여 준다.

  python src/sources.py            → data/processed/item_sources.jsonl (CORPUS=<태그>면 item_sources_<태그>.jsonl)
"""
import json
import re
from pathlib import Path

from tqdm import tqdm

from agent import parse
from corpus import item_sources_path, load_corpus
from retrieve import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = item_sources_path()
DEPTH = 100  # 지문당 BM25 상위 문서 수 (300까지 늘려도 찾는 원문이 거의 늘지 않았음)

SPLIT = re.compile(r"(?<=다)\.\s*|(?<=함)\.\s*|\n|(?=\[\d+\])|(?=\s[가-하]\.\s)")


def norm(s):
    return re.sub(r"[^0-9A-Za-z가-힣一-鿿]", "", s or "")


def bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def sentences(d):
    """(원문 문장, 정규화된 문장) 목록. 판례는 요지, 조문은 본문."""
    out = []
    for piece in SPLIT.split(d["text"] or ""):
        piece = piece.strip(" -")
        if len(norm(piece)) >= 15:
            out.append((piece, norm(piece)))
    return out


def best_source(item, docs, cache):
    """지문 글자 2-gram 중 원문 문장에 들어 있는 비율(포함도)이 가장 높은 문장. 반환: (포함도, 문서 id, 원문 문장)"""
    target = bigrams(norm(item))
    best = (0.0, None, None)
    for d in docs:
        if d["id"] not in cache:
            cache[d["id"]] = [(raw, bigrams(n)) for raw, n in sentences(d)]
        for raw, bg in cache[d["id"]]:
            score = len(target & bg) / max(1, len(target))
            if score > best[0]:
                best = (score, d["id"], raw)
    return best


# 판결요지 안의 의견 구분 표시: [반대의견], [대법관 ○○○의 별개의견], 재판관 ○○의 반대의견 …
OPINION = re.compile(r"\[[^\]]{0,60}의견[^\]]{0,10}\]|재판관[^.\n\[\]]{0,80}?의견")


def in_dissent(doc_text, sentence):
    """원문 문장이 반대·별개·소수의견 부분에 있는지 (문장 앞의 마지막 의견 표시로 판단)."""
    pos = (doc_text or "").find(sentence[:30])
    if pos < 0:
        return False
    marks = [m.group(0) for m in OPINION.finditer(doc_text) if m.start() <= pos + 2]
    return bool(marks) and bool(re.search("반대|별개|소수", marks[-1])) and "다수의견에 대한" not in marks[-1]


def compare(item, sentence, ctx=4, max_changes=6):
    """어절 단위로 원문 문장과 지문을 맞춰 보고 (지문과 겹치는 원문 구간, 바뀐 표현 목록)을 돌려준다.
    바뀐 표현: (원문 표현, 지문 표현). 한쪽이 빈 문자열이면 추가·삭제."""
    from difflib import SequenceMatcher
    a, b = sentence.split(), item.split()
    ops = SequenceMatcher(None, [norm(t) for t in a], [norm(t) for t in b], autojunk=False).get_opcodes()
    eq = [o for o in ops if o[0] == "equal"]
    if not eq:
        return sentence[:300], []
    lo, hi = eq[0][1], eq[-1][2]  # 지문과 맞춰진 원문 구간 (그 밖의 원문은 지문이 가져오지 않은 부분)
    changes = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        if i2 <= lo:  # 맞춰진 구간 앞: 지문 앞부분과 길이가 비슷한 원문 끝부분만 비교
            i1 = max(i1, i2 - (j2 - j1) - 1) if j2 > j1 else i2
        elif i1 >= hi:  # 맞춰진 구간 뒤
            i2 = min(i2, i1 + (j2 - j1) + 1) if j2 > j1 else i1
        src, itm = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if norm(src) == norm(itm) or not (src or itm):
            continue
        if len(src) > 40:  # 긴 이유 구절 생략·축약은 대개 뜻이 그대로라 앞뒤만 보여 준다
            src = f"{src[:15]} … {src[-15:]}"
        changes.append((src, itm))
    s, e = max(0, lo - ctx), min(len(a), hi + ctx)
    span = ("…" if s else "") + " ".join(a[s:e]) + ("…" if e < len(a) else "")
    if len(span) > 600:  # 결론(…볼 수 없다)이 끝에 오므로 뒤쪽을 더 남긴다
        span = f"{span[:250]} … {span[-330:]}"
    return span, changes[:max_changes] + ([("…", f"외 {len(changes) - max_changes}곳")] if len(changes) > max_changes else [])


def load_sources():
    """{문항 id: {지문 라벨: {sim, doc, sentence}}}. 파일이 없으면 만든다 (CPU 1~2분)."""
    if not OUT.exists():
        main()
    return {r["id"]: r["items"] for r in map(json.loads, open(OUT, encoding="utf-8"))}


LABEL_ORDER = "①②③④⑤ㄱㄴㄷㄹㅁㅂㅅ"


def attach_sources(question, ctx, src_items, by_id, th=0.7, first=False):
    """원문 문장(포함도 th 이상)을 찾은 지문마다 원문 문서를 자료에 넣고(이미 있으면 그 지문 태그만 추가) 대조표를 만든다.
    first: 원문 문서를 자료 맨 앞(지문 순서대로)으로 옮긴다 (--source-first). 아니면 없던 문서만 맨 뒤에 붙인다 (--rematch-from).
    반환: (자료 목록, [(라벨, 자료 번호, 원문 구간, 바뀐 표현, 반대의견 여부)]). 해당 지문이 없으면 rows가 비어 있다."""
    parsed = parse(question)
    if not parsed:
        return ctx, []
    ctx = [dict(d, _for=list(d.get("_for") or [])) for d in ctx]
    have = {d["id"]: d for d in ctx}
    hits = [(lab, s) for lab, s in src_items.items()
            if s["sim"] >= th and lab in parsed["items"] and s["doc"] in by_id]
    for lab, s in hits:
        if s["doc"] not in have:
            have[s["doc"]] = {**by_id[s["doc"]], "_for": []}
            ctx.append(have[s["doc"]])
        if lab not in have[s["doc"]]["_for"]:
            have[s["doc"]]["_for"].append(lab)
    if first:
        lead = list(dict.fromkeys(s["doc"] for _, s in sorted(hits, key=lambda h: LABEL_ORDER.find(h[0]))))
        ctx = [have[i] for i in lead] + [d for d in ctx if d["id"] not in set(lead)]
    idx = {d["id"]: n for n, d in enumerate(ctx)}
    rows = []
    for lab, s in hits:
        span, changes = compare(parsed["items"][lab], s["sentence"])
        rows.append((lab, idx[s["doc"]] + 1, span, changes, in_dissent(have[s["doc"]]["text"], s["sentence"])))
    return ctx, rows


def main():
    corpus = load_corpus()
    exam = [json.loads(l) for l in open(PROC / "exam.jsonl", encoding="utf-8")]
    bm25 = BM25Retriever(corpus)
    cache = {}
    with open(OUT, "w", encoding="utf-8") as f:
        for it in tqdm(exam, desc="item-sources"):
            parsed = parse(it["question"])
            items = {}
            for lab, text in (parsed["items"].items() if parsed else []):
                score, doc, sent = best_source(text, bm25.search(text, it["subject"], DEPTH), cache)
                items[lab] = {"sim": round(score, 3), "doc": doc, "sentence": sent}
            f.write(json.dumps({"id": it["id"], "items": items}, ensure_ascii=False) + "\n")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
