"""outputs/*.jsonl 결과를 표로 비교한다. 기준선 대비 이긴/진 문항과 McNemar 정확검정 p값 포함.

  python src/compare.py                 # 기준선: b0
  python src/compare.py --base bm25_k5  # 기준선 지정
  python src/compare.py --md            # 노션·PPT에 붙일 markdown 표
  python src/compare.py --years 2024,2025   # 설정 고르기용(dev) 300문항
  python src/compare.py --years 2026        # 최종 보고용(test) 150문항 — 설정을 고를 때는 보지 않는다
  python src/compare.py --dir results/ablation   # 저장된 결과(.jsonl.gz)로 비교 (API·GPU 불필요)
"""
import argparse
import gzip
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBJECTS = ["공법", "형사법", "민사법"]


def run_name(path):
    """outputs/<이름>.jsonl 또는 results/…/<이름>.jsonl.gz → <이름>"""
    return path.name.removesuffix(".gz").removesuffix(".jsonl")


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def cost_of(u):
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="b0")
    p.add_argument("--md", action="store_true")
    p.add_argument("--years", default="", help="쉼표 구분 연도만 집계 (예: 2024,2025). 비우면 전체")
    p.add_argument("--dir", default="outputs",
                   help="결과 폴더, 쉼표로 여러 개 (예: outputs,results/final,results/ablation). 같은 이름이면 앞 폴더 우선")
    p.add_argument("--runs", default="", help="쉼표 구분: 이 실행들만 표에 넣는다 (기준 실행은 항상 포함)")
    args = p.parse_args()

    keep = set(args.runs.split(",")) | {args.base} if args.runs else None
    runs = {}
    for d in args.dir.split(","):
        folder = ROOT / d.strip()
        for f in sorted([*folder.glob("*.jsonl"), *folder.glob("*.jsonl.gz")]):
            name = run_name(f)
            if (name in runs or name.endswith((".retrieval", ".partial", ".samples")) or name.startswith("smoke")
                    or (keep and name not in keep)):
                continue
            runs[name] = load(f)
    runs = {k: v for k, v in runs.items() if len(v) == 450} or runs  # 전체 실행만 비교 (없으면 전부)
    if args.years:
        years = tuple(args.years.split(","))
        runs = {k: {i: r for i, r in v.items() if i.startswith(years)} for k, v in runs.items()}
        print(f"[{args.years}년 {len(next(iter(runs.values())))}문항만 집계]")
    base = runs.get(args.base)

    rows = []
    for name, res in runs.items():
        rs = list(res.values())
        acc = sum(r["correct"] for r in rs) / len(rs)
        subj = " / ".join(f"{100 * sum(r['correct'] for r in rs if r['subject'] == s) / max(1, sum(r['subject'] == s for r in rs)):.1f}"
                          for s in SUBJECTS)
        if base and name != args.base:
            win = sum(r["correct"] and not base[i]["correct"] for i, r in res.items() if i in base)
            lose = sum(not r["correct"] and base[i]["correct"] for i, r in res.items() if i in base)
            vs, pv = f"{win} : {lose}", f"{mcnemar_p(win, lose):.3g}"
        else:
            vs, pv = "–", "–"
        ndoc = sum(len(r["contexts"]) for r in rs) / len(rs)
        rows.append((acc, name, f"{100 * acc:.2f}% ({sum(r['correct'] for r in rs)})", subj, vs, pv,
                     f"{ndoc:.1f}", f"${sum(cost_of(u) for r in rs for key, u in r.items() if key == 'usage' or key.endswith('_usage')):.2f}"))
    rows.sort(reverse=True)

    head = ["설정", "정확도", "공법 / 형사법 / 민사법", f"{args.base} 대비 (이김:짐)", "p값", "평균 문서", "비용"]
    if args.md:
        print("| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
        for r in rows:
            print("| " + " | ".join(r[1:]) + " |")
    else:
        for r in rows:
            print("  ".join(f"{x:<22}" if i == 0 else str(x) for i, x in enumerate(r[1:])))


if __name__ == "__main__":
    main()
