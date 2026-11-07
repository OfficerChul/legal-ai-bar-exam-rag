"""Collect every runs/*_2024_2025_2026.jsonl into one table (markdown), with McNemar vs a reference run.

    python results_table.py [--ref runs/b1_arctic_ko_2024_2025_2026.jsonl] [--out reports/suhee_results.md]
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

RUNS = Path(__file__).parent / "runs"
LABELS = {
    "b0": "B0 무검색 (팀 baseline)",
    "b1_arctic_ko": "B1 arctic-ko dense top-10 (팀 baseline 재현)",
    "b1_arctic_ko_hybrid": "B1 + BM25 RRF hybrid (팀 설정 재현)",
    "b1_arctic_ko_hybrid_qwen4b50": "B1 hybrid + Qwen3-Reranker-4B top-50 (팀 최고 설정 재현)",
    "suhee_arctic_ko_c12s4": "지문별 검색 + 조문 전용 색인(판례12/조문4) + 인용 라우터 [arctic-ko]",
    "suhee_arctic_ko_c12s4_rrqwen06b20": "  + 지문별 Qwen3-Reranker-0.6B (후보 20)",
    "suhee_arctic_ko_c12s4_hyb": "  + 지문별 BM25 hybrid",
    "suhee_arctic_ko_c12s4_rec": "  + 2020년 이후 판례 recency 가중(+0.03)",
    "suhee_arctic_ko_c20s6": "  판례 20 / 조문 6 (context 확대)",
    "suhee_arctic_ko_c12s4_roff": "  reasoning off (thinking 비활성)",
    "suhee_arctic_ko_c12s4_v3": "  self-consistency 3표 다수결 (T=0.7)",
    "suhee_bge_m3_c12s4": "지문별 검색 [bge-m3]",
    "suhee_kure_c12s4": "지문별 검색 [KURE-v1]",
    "suhee_qwen3emb_c12s4": "지문별 검색 [Qwen3-Embedding-0.6B]",
}


def load(path):
    with open(path, encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(l) for l in f])
    df["correct"] = df["pred"] == df["gold"]
    if "pred_code" in df:
        df["correct_code"] = df["pred_code"].fillna(df["pred"]) == df["gold"]
    return df.set_index("id")


def mcnemar(ref, df):
    ids = ref.index.intersection(df.index)
    a, b = ref.loc[ids, "correct"], df.loc[ids, "correct"]
    wins, losses = int((~a & b).sum()), int((a & ~b).sum())
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    return wins, losses, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(RUNS / "b1_arctic_ko_2024_2025_2026.jsonl"))
    ap.add_argument("--out", default="reports/suhee_results.md")
    args = ap.parse_args()
    ref = load(args.ref) if Path(args.ref).exists() else None
    rows = []
    groups = {}
    for path in sorted(RUNS.glob("*_2024_2025_2026*.jsonl")):
        if ".dryrun" in path.name:
            continue
        key = path.name.split("_2024_2025_2026")[0]          # shards name_2024_2025_2026.s0.jsonl merge here
        groups.setdefault(key, []).append(path)
    for key, paths in groups.items():
        path = paths[0]
        df = pd.concat([load(p) for p in paths])
        usage = df["usage"].map(lambda u: u or {})
        subj = df.groupby("subject")["correct"].mean()
        row = {
            "설정": LABELS.get(key, key), "run": key, "n": len(df),
            "정확도": df["correct"].mean() * 100,
            "코드결합": df["correct_code"].mean() * 100 if "correct_code" in df else float("nan"),
            "공법": subj.get("공법", float("nan")) * 100, "형사법": subj.get("형사법", float("nan")) * 100,
            "민사법": subj.get("민사법", float("nan")) * 100,
            "비용$": usage.map(lambda u: u.get("cost", 0)).sum(),
            "prompt tok": usage.map(lambda u: u.get("prompt_tokens", 0)).mean(),
            "compl tok": usage.map(lambda u: u.get("completion_tokens", 0)).mean(),
        }
        if ref is not None and key != Path(args.ref).name.split("_2024_2025_2026")[0]:
            w, l, p = mcnemar(ref, df)
            row["vs B1 (이김:짐)"] = f"{w}:{l}"
            row["p"] = p
        rows.append(row)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.drop(columns=["run"]).round(2).to_string(index=False))
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    lines = ["# 결과 테이블 (2024~2026 변호사시험 450문항, Qwen 3.7 Flash)", "",
             f"기준선(McNemar 쌍대 비교 대상): `{Path(args.ref).name}`. 코드결합 = 모델의 지문별 O/X를 코드로 조합한 답 (판단 불가 시 모델 답).", "",
             "| 설정 | n | 정확도 | 코드결합 | 공법 | 형사법 | 민사법 | vs B1 이김:짐 | p | 비용$ | prompt tok | compl tok |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: "" if (isinstance(v, float) and math.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))
        lines.append(f"| {r['설정']} | {r['n']} | {f(r['정확도'])} | {f(r['코드결합'])} | {f(r['공법'])} | {f(r['형사법'])} | {f(r['민사법'])} "
                     f"| {r.get('vs B1 (이김:짐)', '')} | {f(r.get('p', float('nan')))} | {r['비용$']:.3f} | {r['prompt tok']:.0f} | {r['compl tok']:.0f} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
