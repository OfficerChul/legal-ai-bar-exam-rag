"""4단계 다수결을 몇 %의 문항에 적용할지, 저장된 표본만으로 비교한다 (LLM 호출 없음, 무료).

표본: results/vote/<3단계>_vote.samples.jsonl.gz
  - 추론 상위 135문항: 표본 8개 (revote.py --n 8)
  - 나머지 315문항: 표본 4개 (revote.py --top 1.0 --n 4)

상위 135문항은 8개 중 4개를 고르는 70가지 조합의 평균을, 나머지는 표본 4개를 그대로 써서 기대 정확도를 낸다.
표본 파일은 끝난 순서대로 쌓여 있어서 앞에서 4개를 자르면 결과가 부풀려지므로(아래 첫 표), 조합 평균을 쓴다.

  python tools/vote_scope.py
"""
import gzip
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from revote import pick, reasoning_tokens  # noqa: E402

FC = "bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc"


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def vote(orig, got):
    preds = [orig] + list(got)
    top = Counter(x for x in preds if x).most_common()
    return orig if not top or (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]


def main():
    fc = {r["id"]: r for r in load(ROOT / "results/final" / f"{FC}.jsonl.gz")}
    samples = {}
    for s in load(ROOT / "results/vote" / f"{FC}_vote.samples.jsonl.gz"):
        samples.setdefault(s["id"], []).append(s)
    order = [r["id"] for r in sorted(fc.values(), key=reasoning_tokens, reverse=True)]
    top = set(order[:135])
    ans = {i: r["answer"] for i, r in fc.items()}
    ok = lambda i, got: vote(fc[i]["pred"], [s["pred"] for s in got]) == ans[i]

    print("1) 표본이 끝난 순서별 정확도 (추론 상위 135문항, 문항당 8개)")
    for k in range(8):
        acc = mean(samples[i][k]["pred"] == ans[i] for i in top)
        tok = mean(reasoning_tokens(samples[i][k]) for i in top)
        print(f"   {k + 1}번째로 끝난 표본: 정확도 {100 * acc:.1f}%, 추론 토큰 평균 {tok:,.0f}")

    def total(rule):
        return 100 * sum(rule(i) if i in top else fc[i]["correct"] for i in fc) / 450

    print("\n2) 상위 30% 투표에 쓰는 표본 4개를 어떻게 고르느냐에 따른 정확도")
    print(f"   앞 4개 (먼저 끝난 4개):     {total(lambda i: ok(i, samples[i][:4])):.2f}%")
    print(f"   뒤 4개 (늦게 끝난 4개):     {total(lambda i: ok(i, samples[i][4:8])):.2f}%")
    print(f"   revote.pick (고정 무작위):  {total(lambda i: ok(i, pick(samples[i], 4, i))):.2f}%")
    print(f"   70가지 조합 평균:           {total(lambda i: mean(ok(i, c) for c in combinations(samples[i][:8], 4))):.2f}%")
    print(f"   8개 전부:                   {total(lambda i: ok(i, samples[i][:8])):.2f}%")

    print("\n3) 투표할 문항 비율별 기대 정확도 (추론 토큰 순으로 위에서부터)")
    exp = {i: (mean(ok(i, c) for c in combinations(samples[i][:8], 4)) if i in top else float(ok(i, samples[i][:4])))
           for i in fc}
    print("   | 비율 | 문항 | 정확도 | dev | test |")
    print("   | --- | --- | --- | --- | --- |")
    for frac in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        sel = set(order[:round(450 * frac)])
        v = {i: exp[i] if i in sel else fc[i]["correct"] for i in fc}
        dev = 100 * sum(x for i, x in v.items() if not i.startswith("2026")) / 300
        test = 100 * sum(x for i, x in v.items() if i.startswith("2026")) / 150
        print(f"   | {int(frac * 100)}% | {len(sel)} | {100 * sum(v.values()) / 450:.2f} | {dev:.2f} | {test:.2f} |")

    rest = [i for i in fc if i not in top]
    before = sum(fc[i]["correct"] for i in rest)
    after = sum(ok(i, samples[i][:4]) for i in rest)
    per = mean(s["pred"] == ans[i] for i in rest for s in samples[i][:4])
    print(f"\n4) 상위 30% 밖의 {len(rest)}문항: 투표 전 정답 {before} → 투표 후 {after}, 표본 1개 정확도 {100 * per:.1f}%")


if __name__ == "__main__":
    main()
