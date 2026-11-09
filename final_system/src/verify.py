"""근거 검증 (--prompt aligned 응답 전용, LLM 호출 없음).

응답의 지문별 블록([ㄱ] / [지문 ①] ...)에서 '근거: (n) "인용문"'과 '판정: ○/×'를 뽑아
  1) 인용 번호 (n)이 실제 첨부 문서 번호인지
  2) 따옴표 속 인용문이 그 문서 원문에 그대로 있는지 (공백·문장부호 무시, '…'로 생략한 구간은 나눠서 대조)
  3) 지문 판정이 정답과 맞는지 (정답 선지에서 역산, diagnose.gold_truth)
를 지문 단위로 기록하고, '원문과 일치하는 근거가 있는 판정'이 얼마나 정확한지 집계한다.

  python src/verify.py --run bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln
"""
import argparse
import collections
import csv
import json
import re
from pathlib import Path

from agent import parse
from diagnose import gold_truth

ROOT = Path(__file__).resolve().parent.parent
LABELS = "①②③④⑤ㄱㄴㄷㄹㅁㅂㅅ"
HEADER = re.compile(rf"^[\s*#>\-]*\[?\s*(?:지문\s*(?:라벨)?\s*[:：]?\s*)?\]?\s*\[?\s*([{LABELS}])\s*\]?(?=[\s.)\]:]|$)")
VERDICT = re.compile(r"판정\s*[:：]\s*\**\s*([○×OX]|옳|틀)")
QUOTE = re.compile(r"[“\"]([^”\"]{8,})[”\"]")
DOC_REF = re.compile(r"\((\d{1,2})\)")
NO_EVIDENCE = re.compile(r"근거\s*자료\s*없음")


def norm(s):
    return re.sub(r"[^0-9A-Za-z가-힣一-鿿]", "", s or "")


def blocks(response):
    """지문 라벨 → 블록 텍스트 (같은 라벨이 다시 나오면 첫 블록만)."""
    out, cur, buf = {}, None, []
    for line in (response or "").splitlines():
        m = HEADER.match(line) if len(line.strip()) <= 30 else None
        if m:
            if cur and cur not in out:
                out[cur] = "\n".join(buf)
            cur, buf = m.group(1), []
        elif cur:
            buf.append(line)
    if cur and cur not in out:
        out[cur] = "\n".join(buf)
    return out


def check_item(text, docs):
    """반환: (근거 유형, 판정 True/False/None, 인용 문서 번호 유효 여부)"""
    v = VERDICT.findall(text)
    verdict = None if not v else v[-1] in ("○", "O", "옳")
    evidence = text.split("대조")[0]  # '근거:' 줄만 (대조 설명 속 따옴표 제외)
    refs = [int(n) for n in DOC_REF.findall(evidence)]
    valid = all(1 <= n <= len(docs) for n in refs)
    quotes = QUOTE.findall(evidence)
    if NO_EVIDENCE.search(evidence) and not quotes:
        return "근거 없음 명시", verdict, valid
    if not quotes:
        return "인용문 없음", verdict, valid
    pool = [docs[n - 1] for n in refs if 1 <= n <= len(docs)] or docs
    hay = norm(" ".join(f"{d['title']} {d['issue']} {d['text']}" for d in pool))
    parts = [norm(p) for q in quotes for p in re.split(r"…|\.\.\.|\(중략\)", q)]
    parts = [p for p in parts if len(p) >= 8]
    if parts and all(p in hay for p in parts):
        return "원문 일치", verdict, valid
    return "원문 불일치", verdict, valid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln")
    p.add_argument("--dir", default="outputs", help="결과 폴더 (저장된 결과는 results/final, .jsonl.gz도 읽음)")
    args = p.parse_args()

    import gzip
    corpus = {d["id"]: d for d in map(json.loads, open(ROOT / "data/processed/corpus.jsonl", encoding="utf-8"))}
    path = ROOT / args.dir / f"{args.run}.jsonl"
    if not path.exists() and path.with_suffix(".jsonl.gz").exists():
        path = path.with_suffix(".jsonl.gz")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        run = [json.loads(l) for l in f]

    items, rows = [], []
    for r in run:
        parsed = parse(r["question"])
        if not parsed or r["answer"] not in parsed["choices"]:
            continue
        gold = gold_truth(parsed, r["answer"])
        docs = [corpus[i] for i in r["contexts"]]
        bl = blocks(r["response"])
        per = []
        for lab in parsed["items"]:
            if lab not in bl:
                per.append(("블록 없음", None, True))
                continue
            kind, verdict, valid = check_item(bl[lab], docs)
            per.append((kind, verdict, valid))
            items.append(dict(id=r["id"], subject=r["subject"], label=lab, kind=kind, valid_ref=valid,
                              judged=verdict is not None, item_correct=verdict == gold[lab],
                              question_correct=r["correct"]))
        grounded = sum(k == "원문 일치" for k, _, _ in per)
        rows.append(dict(id=r["id"], subject=r["subject"], correct=r["correct"], n_items=len(per),
                         원문일치=grounded, 원문불일치=sum(k == "원문 불일치" for k, _, _ in per),
                         근거없음=sum(k in ("근거 없음 명시", "인용문 없음") for k, _, _ in per),
                         블록없음=sum(k == "블록 없음" for k, _, _ in per),
                         잘못된문서번호=sum(not v for _, _, v in per)))

    print(f"[{args.run}] 지문 {len(items)}개 (문항 {len(rows)}개)")
    by = collections.defaultdict(list)
    for it in items:
        by[it["kind"]].append(it)
    for kind in ["원문 일치", "원문 불일치", "인용문 없음", "근거 없음 명시"]:
        g = [it for it in by[kind] if it["judged"]]
        if by[kind]:
            print(f"  {kind:10s} {len(by[kind]):5d}개 ({len(by[kind]) / len(items):5.1%})  "
                  f"지문 판정 정확도 {sum(it['item_correct'] for it in g) / max(1, len(g)):.1%}")
    print(f"  존재하지 않는 문서 번호를 인용한 지문 {sum(not it['valid_ref'] for it in items)}개")
    full = [r for r in rows if r["원문일치"] == r["n_items"]]
    print(f"  모든 지문이 원문 일치 근거를 가진 문항 {len(full)}개 → 정답률 {sum(r['correct'] for r in full) / max(1, len(full)):.1%}"
          f" (나머지 {len(rows) - len(full)}개 → {sum(r['correct'] for r in rows if r not in full) / max(1, len(rows) - len(full)):.1%})")

    out = ROOT / f"근거검증_{args.run}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {out.name}")


if __name__ == "__main__":
    main()
