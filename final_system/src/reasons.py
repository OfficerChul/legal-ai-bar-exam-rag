"""판결 이유 전문 의미 검색 (LLM 호출 없음, GPU 권장).

지금 코퍼스는 판결요지만 쓴다. 틀린 지문의 약 6할은 요지에 근거가 없었는데, 일부는 판결 '이유'에만 있었다
(글자 겹침으로는 근거 없는 틀린 지문 93개 중 6개만 찾음, 모두 공법). 표현이 다른 근거를 잡으려고 이유 전문을 의미 검색한다.

1) 이유를 문장 단위로 잘라 350~800자 문단으로 묶는다 → data/processed/reasons_<과목>.jsonl
2) arctic-ko로 임베딩한다 (dense.DenseRetriever 재사용, data/index에 캐시. T4로 공법 약 30분)
3) 과목의 모든 지문마다 의미가 가장 가까운 이유 문단 3개를 찾는다 → data/processed/reason_hits_<과목>.jsonl
4) --from 결과 파일이 있으면, 지금 틀린 지문에 대해 찾은 문단과 점수 분포를 출력한다 (근거로 쓸 만한지 사람이 판단)

  python src/reasons.py --subject 공법 --from bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc_vote4
"""
import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np
from tqdm import tqdm

from corpus import item_sources_path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "legal-AI"
SPLIT = re.compile(r"(?<=다)\.\s+|(?<=함)\.\s+|\n+")
SHEETS = {"공법": ["행정"], "형사법": ["형사"], "민사법": ["민사", "가사"]}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def segments(text, lo=350, hi=800):
    """문장을 이어 붙여 lo~hi자 문단으로 (arctic-ko 512토큰 안). hi보다 긴 문장은 hi자씩 자르고 80자 미만 자투리는 버린다."""
    out, buf = [], ""
    for s in SPLIT.split(text or ""):
        s = s.strip()
        while len(s) > hi:
            out.append(s[:hi])
            s = s[hi:]
        if not s:
            continue
        if buf and len(buf) + len(s) + 1 > hi:
            out.append(buf)
            buf = ""
        buf = f"{buf} {s}".strip()
        if len(buf) >= lo:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return [s for s in out if len(s) >= 80]


def build(subject):
    path = PROC / f"reasons_{subject}.jsonl"
    if path.exists():
        return load_jsonl(path)
    import pandas as pd
    rows = []
    for sheet in SHEETS[subject]:
        df = pd.read_excel(RAW / "general_court.xlsx", sheet_name=sheet)
        cols = [c for c in df.columns if str(c).startswith("이유")]
        for _, r in tqdm(df.iterrows(), total=len(df), desc=f"이유 문단 ({sheet})"):
            text = "\n".join(r[c] for c in cols if isinstance(r[c], str))
            rows += [(str(r["판결번호"]), f"판결 이유/{sheet}", s) for s in segments(text)]
    if subject == "공법":
        df = pd.read_excel(RAW / "const_court.xlsx")
        cols = [c for c in df.columns if str(c).startswith("이유")]
        for _, r in tqdm(df.iterrows(), total=len(df), desc="이유 문단 (헌재)"):
            text = "\n".join(r[c] for c in cols if isinstance(r[c], str))
            rows += [(str(r["판결번호"]), "헌재 결정 이유", s) for s in segments(text)]
    docs = [{"id": f"rs-{subject}-{n}", "subject": subject, "source": src, "title": title, "issue": "", "text": s}
            for n, (title, src, s) in enumerate(rows)]
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return docs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="공법", choices=list(SHEETS))
    p.add_argument("--top", type=int, default=3, help="지문마다 저장할 이유 문단 수")
    p.add_argument("--from", dest="src", default=None, help="틀린 지문 진단에 쓸 결과 파일 이름 (outputs/<이름>.jsonl)")
    args = p.parse_args()

    docs = build(args.subject)
    print(f"{args.subject} 판결 이유 문단 {len(docs)}개 (판결 {len({d['title'] for d in docs})}건)")

    from dense import DenseRetriever
    from retrieve import option_items
    dr = DenseRetriever("arctic-ko", docs, cache_key="")  # 처음 한 번 임베딩, 이후 data/index의 캐시를 읽음 (코퍼스 변형과 무관)
    D, E = dr.by_subject[args.subject]
    exam = [it for it in load_jsonl(PROC / "exam.jsonl") if it["subject"] == args.subject]
    queries = [(it["id"], lab, text) for it in exam for lab, text in option_items(it["question"])]
    Q = dr.encode_queries([q for _, _, q in queries])
    hits = {}
    for s in tqdm(range(0, len(Q), 64), desc="이유 검색"):
        sc = Q[s:s + 64] @ E.T
        top = np.argsort(-sc, axis=1)[:, :args.top]
        for (qid, lab, _), row, idx in zip(queries[s:s + 64], sc, top):
            hits.setdefault(qid, {})[lab] = [{"score": round(float(row[i]), 4), "doc": D[i]["id"], "title": D[i]["title"],
                                              "text": D[i]["text"]} for i in idx]
    out = PROC / f"reason_hits_{args.subject}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for qid, items in hits.items():
            f.write(json.dumps({"id": qid, "items": items}, ensure_ascii=False) + "\n")
    print(f"→ {out}")

    if not args.src:
        return
    # 진단: 점수 기준 잡기 + 지금 틀린 지문에 대해 찾은 문단
    from agent import parse
    from diagnose import gold_truth
    from verify import blocks, check_item
    src_sim = {r["id"]: r["items"] for r in load_jsonl(item_sources_path())}
    run = {r["id"]: r for r in load_jsonl(ROOT / "outputs" / f"{args.src}.jsonl")}
    top1 = lambda q, l: hits[q][l][0]["score"]
    known = [top1(q, l) for q, items in src_sim.items() if q in hits for l, s in items.items()
             if l in hits[q] and s["sim"] >= 0.7]
    nosrc = [top1(q, l) for q, items in src_sim.items() if q in hits for l, s in items.items()
             if l in hits[q] and s["sim"] < 0.5]
    q4 = lambda xs: " / ".join(f"{np.percentile(xs, p):.3f}" for p in (25, 50, 75))
    print(f"\n이유 1위 점수 사분위(25/50/75%) — 요지에 원문이 있는 지문(포함도≥0.7, {len(known)}개): {q4(known)} | "
          f"요지에 근거 없는 지문(<0.5, {len(nosrc)}개): {q4(nosrc)}")

    wrong = []
    for qid, r in run.items():
        if r["subject"] != args.subject or r["correct"] or qid not in hits:
            continue
        parsed = parse(r["question"])
        if not parsed or r["answer"] not in parsed["choices"]:
            continue
        gold, bl = gold_truth(parsed, r["answer"]), blocks(r["response"])
        for lab, text in parsed["items"].items():
            v = check_item(bl[lab], [])[1] if lab in bl else None
            if v is not None and v != gold[lab] and lab in hits[qid]:
                wrong.append((qid, lab, gold[lab], text, src_sim.get(qid, {}).get(lab, {}).get("sim", 0), hits[qid][lab][0]))
    print(f"\n틀린 {args.subject} 지문 {len(wrong)}개 — 이유에서 1위로 찾은 문단 (점수 높은 순)")
    for qid, lab, g, text, sim, h in sorted(wrong, key=lambda w: -w[5]["score"]):
        print(f"\n[{qid} {lab}] 정답 {'○' if g else '×'} | 요지 포함도 {sim:.2f} | 이유 1위 {h['score']:.3f} {h['title']}")
        print(f"  지문: {re.sub(chr(10), ' ', text)[:150]}")
        print(f"  이유: {re.sub(chr(10), ' ', h['text'])[:300]}")


if __name__ == "__main__":
    main()
