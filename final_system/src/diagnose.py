"""문항별 자동 진단 (LLM 호출 없음, 무료).

정답 선지로부터 각 지문의 정답 ○/×를 역산하고(agent.parse), 모델 응답에서 지문별 ○/× 판정과 인용을 뽑아
  - 어느 지문을 틀렸는지, 그 지문에 근거 문서를 인용했는지
  - 응답 속 판정과 최종 답이 서로 맞는지(판정→답 변환 실수)
  - 인용한 판례번호·조문이 첨부 문서/코퍼스에 실제로 있는지
  - 여러 실험에서 이 문제를 몇 번 맞혔는지(안정성)
를 문항마다 기록하고 집계한다.

예)
  python src/diagnose.py --run bm25+arctic-ko_k5_opt_exp_fix --others b0,bm25_k5,bm25+arctic-ko_k5_opt_exp
"""
import argparse
import collections
import csv
import json
import re
from pathlib import Path

from agent import choose, parse

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# 지문 머리(줄 처음의 '① ', '**ㄱ.', '- ㄴ)' 등) 바로 뒤에서 찾는 판정 표현. 부정 표현을 먼저 검사한다('옳지 않'에 '옳'이 들어 있음)
HEAD_FALSE = r"옳지\s*않|틀|오류|잘못|부적절|타당하지\s*않|맞지\s*않|거짓|×|\(\s*X\s*\)|부합하지\s*않"
HEAD_TRUE = r"옳|맞|올바|타당|정확|적절|○|\(\s*O\s*\)|\(\s*참\s*\)|참\s*\)|부합"
HEAD = re.compile(f"({HEAD_FALSE})|({HEAD_TRUE})")
# 머리에 판정이 없으면 그 지문 단락의 결론 문장에서 찾는다 (본문 서술 속 '거짓'·'잘못' 오탐을 피하려고 문장 끝 표현만)
TAIL_FALSE = r"옳지\s*않(?:습니다|다|음)|틀립니다|틀린\s*설명|틀렸|잘못된\s*설명|판례와\s*(?:정반대|배치|반)|법리에\s*반|부적절합니다"
TAIL_TRUE = r"옳습니다|옳다|옳은\s*설명|올바른\s*설명|판례와\s*일치|부합합니다|타당합니다|정확합니다"
TAIL = re.compile(f"({TAIL_FALSE})|({TAIL_TRUE})")

CASE_NO = re.compile(r"(\d{2,4})\s*([가-힣]{1,3})\s*(\d{1,6})")
LAWS = ["헌법재판소법", "행정기본법", "형사소송법", "민사소송법", "헌법", "형법", "민법", "상법"]
ARTICLE = re.compile(rf"({'|'.join(LAWS)})\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
REF = re.compile(r"참[고조]\s*자료|자료\s*\(?\s*\d|\(\s*\d{1,2}\s*\)\s*(?:\[|[가-하]항|에|의|,|및|번)")


def load(name):
    p = OUT / f"{name}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else None


def gold_truth(parsed, answer):
    """정답 선지에서 각 지문의 정답 ○(True)/×(False)."""
    req = parsed["choices"][answer]
    if parsed["kind"] == "single":
        target = not parsed["neg"]
        return {lab: (target if lab in req else not target) for lab in parsed["items"]}
    return dict(req)


def segments(response, labels):
    """응답을 지문 머리 기준으로 나눈다. 반환: {라벨: 단락}"""
    pat = re.compile(r"(?:^|\n)[ \t>*#\-\[(]*(" + "|".join(map(re.escape, labels)) + r")(?=[\s.)\]:*（,])")
    hits = [(m.group(1), m.end()) for m in pat.finditer(response)]
    seg = {}
    for i, (lab, start) in enumerate(hits):
        end = hits[i + 1][1] if i + 1 < len(hits) else len(response)
        if lab not in seg:  # 첫 등장만 (결론부 '따라서 ㄱ, ㄴ'은 줄 처음이 아니라 대개 안 걸림)
            seg[lab] = response[start:end]
    return seg


def verdict(seg):
    m = HEAD.search(seg[:40])
    if m:
        return m.group(1) is None
    hits = list(TAIL.finditer(seg))
    if hits:
        return hits[-1].group(1) is None
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="bm25+arctic-ko_k5_opt_exp_fix")
    p.add_argument("--others", default="b0,bm25_k5,bm25+arctic-ko_k5_opt_cite,bm25+arctic-ko_k5_opt_exp,"
                                       "bm25+arctic-ko_k10_opt_exp,bm25+arctic-ko_k5_opt_exp_item")
    args = p.parse_args()

    run = load(args.run)
    others = {n: r for n in args.others.split(",") if (r := load(n))}
    corpus = {d["id"]: d for d in map(json.loads, open(ROOT / "data/processed/corpus.jsonl", encoding="utf-8"))}
    norm = lambda s: re.sub(r"\s", "", s)
    case_title = {}
    for d in corpus.values():
        for m in CASE_NO.finditer(d["title"]):
            case_title.setdefault(norm(m.group(0)), d["id"])

    rows = []
    for qid, r in run.items():
        parsed = parse(r["question"])
        row = dict(id=qid, subject=r["subject"], kind=parsed["kind"] if parsed else "기타",
                   neg=parsed["neg"] if parsed else "", answer=r["answer"], pred=r["pred"], correct=r["correct"])
        ctx = set(r["contexts"])
        resp = r["response"] or ""

        # 인용 검증: 판례번호·조문
        cases = {norm(m.group(0)) for m in CASE_NO.finditer(resp) if len(m.group(1)) in (2, 4)}
        arts = {f"st-{l}-제{a}조" + (f"의{s}" if s else "") for l, a, s in ARTICLE.findall(resp)}
        row["인용판례"] = len(cases)
        row["첨부문서판례"] = sum(case_title.get(c) in ctx for c in cases)
        row["코퍼스밖판례"] = sum(c not in case_title for c in cases)
        row["인용조문"] = len(arts)
        row["없는조문"] = sum(a not in corpus for a in arts)
        row["참고자료인용"] = bool(REF.search(resp)) or row["첨부문서판례"] > 0

        # 지문별 판정
        wrong_items, wrong_cited, n_known = [], [], 0
        implied = None
        if parsed and r["answer"] in parsed["choices"]:
            gold = gold_truth(parsed, r["answer"])
            seg = segments(resp, list(parsed["items"]))
            model = {lab: verdict(seg[lab]) if lab in seg else None for lab in parsed["items"]}
            n_known = sum(v is not None for v in model.values())
            for lab, v in model.items():
                if v is not None and v != gold[lab]:
                    wrong_items.append(lab)
                    s = seg[lab]
                    cited = bool(REF.search(s)) or any(case_title.get(norm(m.group(0))) in ctx for m in CASE_NO.finditer(s))
                    wrong_cited.append(cited)
            if n_known == len(parsed["items"]):
                implied, _, _ = choose(parsed, {lab: 0.99 if v else 0.01 for lab, v in model.items()})
        row["판정추출"] = f"{n_known}/{len(parsed['items'])}" if parsed else ""
        row["오판지문"] = ",".join(wrong_items)
        row["오판지문_근거인용"] = ",".join("Y" if c else "N" for c in wrong_cited)
        row["판정이가리키는답"] = implied or ""

        # 안정성
        row["b0정답"] = others["b0"][qid]["correct"] if "b0" in others else ""
        rag = [o[qid]["correct"] for n, o in others.items() if n != "b0"] + [r["correct"]]
        row["RAG실험정답수"] = f"{sum(rag)}/{len(rag)}"

        # 진단
        complete = parsed is not None and n_known == len(parsed["items"])
        if r["correct"]:
            if not wrong_items and complete:
                d = "정답·지문판정 모두 정확"
            elif wrong_items:
                d = "정답이나 일부 지문 오판(운)"
            else:
                d = "정답(판정 일부 추출 불가)"
        else:
            if complete and implied == r["answer"]:
                d = "판정→답 변환 실수(지문 판정은 맞음)"
            elif complete and implied != r["pred"]:
                d = "판정과 최종답 불일치"
            elif wrong_items and all(wrong_cited):
                d = "지문 오판·근거 문서 인용함(문서 오독/오적용)"
            elif wrong_items and not any(wrong_cited):
                d = "지문 오판·근거 인용 없음(근거 부재/지식 부족)"
            elif wrong_items:
                d = "지문 오판·인용 혼재"
            else:
                d = "오답(판정 추출 불가)"
        row["진단"] = d
        rows.append(row)

    name = f"문항별진단_{args.run}"
    with open(ROOT / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {name}.csv ({len(rows)}문항)")
    return rows


if __name__ == "__main__":
    main()
