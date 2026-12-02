"""4단계 다수결을 선지 번호 대신 지문 단위로 모으는 실험 (LLM 호출 없음).

revote.py는 표본마다 고른 선지 번호로 다수결한다. 조합형 문항에서는 한 표본이 지문 하나만 잘못 판정해도 선지 번호가 통째로
바뀌므로, 표본들의 지문별 ○/× 판정을 먼저 지문마다 모은 뒤 그 판정과 가장 잘 맞는 선지를 고르면 더 안정적일 수 있다.

  - ovote: 지금 방식 (선지 번호 다수결, 동률이면 원래 답)
  - ivote: 지문별 ○/× 다수결 → 가장 잘 맞는 선지
  - cvote: ivote와 같되, 판정마다 근거 유형(verify.py)별 정확도의 로그 오즈로 가중
           (원문 일치 96.0% → 3.18, 원문 불일치 91.1% → 2.32, 인용문 없음 82.5% → 1.55, 근거 없음 명시 82.2% → 1.53)

원래 답변은 3단계 팩트체커가 뒤집은 지문 판정을 반영해 쓴다. 표본은 revote.py가 저장한 답변 전문을 쓰므로,
답변 전문을 저장하기 전의 표본 파일로는 돌릴 수 없다.

  python src/revote.py --from <3단계 결과> --n 8      # 표본 8개 (답변 전문 포함)
  python src/item_vote.py --from <3단계 결과> --n 8   # 표본 8개 전부
  python src/item_vote.py --from <3단계 결과> --n 4   # 지금 설정과 같은 표 수. 8개 중 4개는 revote.pick과 같은 규칙으로 고름

결과 (2026-11-17, 표본 8개): ovote 87.11 / ivote 87.33 / cvote 87.11%. ivote·cvote가 ovote와 답이 다른 문항은
133개 중 3–5개뿐이라 채택하지 않음.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from agent import parse
from corpus import check_from, load_corpus
from diagnose import gold_truth
from revote import pick
from verify import blocks, check_item

ROOT = Path(__file__).resolve().parent.parent
WEIGHT = {"원문 일치": math.log(0.960 / 0.040), "원문 불일치": math.log(0.911 / 0.089),
          "인용문 없음": math.log(0.825 / 0.175), "근거 없음 명시": math.log(0.822 / 0.178)}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def item_verdicts(response, contexts, labels, corpus, fc=None):
    """반환: {라벨: (판정 True/False, 근거 유형)}. 판정을 못 읽은 지문은 빠진다."""
    docs = [corpus[i] for i in contexts if i in corpus]
    bl = blocks(response)
    out = {}
    for lab in labels:
        if lab not in bl:
            continue
        kind, verdict, _ = check_item(bl[lab], docs)
        if verdict is not None:
            out[lab] = (verdict, kind)
    for e in fc or []:  # 3단계 팩트체커가 뒤집은 판정
        if e.get("flipped") and e.get("checker") is not None and e["label"] in labels:
            out[e["label"]] = (e["checker"], out.get(e["label"], (None, "원문 일치"))[1])
    return out


def option_vote(preds, original):
    top = Counter(x for x in preds if x).most_common()
    return original if not top or (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]


def item_vote(parsed, members, weighted, fallback):
    """members: [{라벨: (판정, 근거 유형)}]. 지문별 가중 표의 합과 가장 잘 맞는 선지. 동률이면 fallback이 후보에 있으면 그것."""
    score = Counter()
    for m in members:
        for lab, (v, kind) in m.items():
            score[lab] += (WEIGHT.get(kind, 1.0) if weighted else 1.0) * (1 if v else -1)
    fit = {}
    for c in parsed["choices"]:
        implied = gold_truth(parsed, c)
        fit[c] = sum(score[lab] if t else -score[lab] for lab, t in implied.items())
    best = max(fit.values())
    cands = [c for c, f in fit.items() if abs(f - best) < 1e-9]
    return fallback if fallback in cands else min(cands)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", required=True, help="3단계 결과 이름 (outputs/<이름>.jsonl)")
    p.add_argument("--n", type=int, default=4, help="문항당 쓸 표본 수 (원래 답 + n개)")
    args = p.parse_args()

    args.src = check_from(args.src)
    run = load_jsonl(ROOT / "outputs" / f"{args.src}.jsonl")
    samples = {}
    for s in load_jsonl(ROOT / "outputs" / f"{args.src}_vote.samples.jsonl"):
        if "response" not in s:
            raise SystemExit("표본 파일에 답변 전문이 없음 → 답변을 저장하도록 고친 revote.py로 새 outputs 폴더에서 다시 뽑을 것")
        samples.setdefault(s["id"], []).append(s)
    corpus = {d["id"]: d for d in load_corpus()}

    results = {"ovote": [], "ivote": [], "cvote": []}
    picked = 0
    for r in run:
        got = pick(samples.get(r["id"], []), args.n, r["id"])
        parsed = parse(r["question"])
        if len(got) < args.n or not parsed or r["answer"] not in parsed["choices"]:
            for k in results:
                results[k].append(r)
            continue
        picked += 1
        labels = list(parsed["items"])
        members = [item_verdicts(r["response"], r["contexts"], labels, corpus, r.get("factcheck"))]
        members += [item_verdicts(s["response"], s["contexts"], labels, corpus) for s in got]
        preds = [r["pred"]] + [s["pred"] for s in got]
        ov = option_vote(preds, r["pred"])
        for k, new in (("ovote", ov), ("ivote", item_vote(parsed, members, False, ov)),
                       ("cvote", item_vote(parsed, members, True, ov))):
            results[k].append({**r, "pred": new, "correct": new == r["answer"], "pre_vote_pred": r["pred"],
                               "revote": preds})

    acc = lambda rs: 100 * sum(x["correct"] for x in rs) / len(rs)
    base = {x["id"]: x["correct"] for x in results["ovote"]}
    print(f"[{args.src}] 표본 {args.n}개가 있는 문항 {picked}개로 비교")
    for k, rs in results.items():
        out = ROOT / "outputs" / f"{args.src}_{k}{args.n}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        dev = [x for x in rs if x["id"].startswith(("2024", "2025"))]
        test = [x for x in rs if x["id"].startswith("2026")]
        line = f"  {k}{args.n}: {acc(rs):.2f}% ({sum(x['correct'] for x in rs)}) | dev {acc(dev):.2f} | test {acc(test):.2f}"
        if k != "ovote":
            b = sum(x["correct"] and not base[x["id"]] for x in rs)
            c = sum(base[x["id"]] and not x["correct"] for x in rs)
            line += f" | ovote 대비 고침 {b} : 망침 {c} (p={mcnemar(b, c):.2f})"
        print(line + f" → {out.name}")


if __name__ == "__main__":
    main()
