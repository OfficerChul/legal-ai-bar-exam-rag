"""Collect runs/*_2024_2025_2026*.jsonl into one markdown table with the configuration spelled out per column,
plus McNemar vs a reference run.

    python results_table.py [--ref runs/b1_arctic_ko_2024_2025_2026.jsonl] [--out reports/suhee_results.md]
"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

RUNS = Path(__file__).parent / "runs"
EMBED = {
    "arctic_ko": "snowflake-arctic-embed-l-v2.0-ko (568M)",
    "bge_m3": "BAAI/bge-m3 (568M)",
    "kure": "KURE-v1 (bge-m3 한국어 튜닝, 568M)",
    "qwen3emb": "Qwen3-Embedding-0.6B",
    "qwen3emb4b": "Qwen3-Embedding-4B",
    "kanana": "kanana-2-3b-embedding",
}
RERANK = {"qwen06b": "Qwen3-Reranker-0.6B", "qwen4b": "Qwen3-Reranker-4B", "qwen8b": "Qwen3-Reranker-8B",
          "eve": "EVE-Rerank-1.0-Legal"}


def describe(key):
    """run-file key -> dict of configuration columns."""
    d = {"코드": key, "검색 단위": "", "임베딩 모델": "-", "문서 수 (판례/조문)": "-", "BM25 hybrid": "-",
         "리랭커": "-", "recency": "-", "thinking": "on", "투표": "1", "비고": ""}
    if key == "b0":
        d.update({"검색 단위": "검색 없음 (closed book)", "비고": "팀 baseline B0"})
        return d
    if key.startswith("b1_"):
        m = re.match(r"b1_(\w+?)(_hybrid)?(?:_(qwen4b|qwen06b|eve)(\d+))?$", key)
        d.update({"검색 단위": "문항 전체 1회", "임베딩 모델": EMBED.get(m.group(1), m.group(1)),
                  "문서 수 (판례/조문)": "top-10 (혼합 색인, 조문 약 3%)",
                  "BM25 hybrid": "O (RRF)" if m.group(2) else "X",
                  "리랭커": f"{RERANK[m.group(3)]} (후보 {m.group(4)})" if m.group(3) else "-",
                  "비고": "팀 baseline B1 재현"})
        return d
    m = re.match(r"suhee_(\w+?)_c(\d+)s(\d+)(.*)$", key)
    emb, kc, ks, rest = m.groups()
    d.update({"검색 단위": "지문별 (ㄱㄴㄷ/①~⑤) + 발문", "임베딩 모델": EMBED.get(emb, emb),
              "문서 수 (판례/조문)": f"{kc} / {ks} (+인용 조문 직접 조회)",
              "BM25 hybrid": "O (지문별 RRF)" if "_hyb" in rest else "X",
              "recency": "2020+ 판례 +0.03" if "_rec" in rest else "-",
              "thinking": "off" if "_roff" in rest else "on"})
    rr = re.search(r"_rr(qwen06b|qwen4b|qwen8b|eve)(\d+)", rest)
    if rr:
        d["리랭커"] = f"{RERANK[rr.group(1)]} (지문별 후보 {rr.group(2)})"
    v = re.search(r"_v(\d+)", rest)
    if v:
        d["투표"] = f"{v.group(1)}표 다수결 (T=0.7)"
    notes = {"_wholequestion": "지문 분해 없이 문항 전체 1회", "_nostatutes": "조문 제외", "_nocases": "판례 제외",
             "_nocite": "인용 라우터 끔", "_bm25only": "BM25만 (dense 없음)", "_random": "무작위 판례 (대조군)",
             "_facts": "사실관계를 지문 쿼리에 접두"}
    d["비고"] = ", ".join(v for k, v in notes.items() if k in rest)
    return d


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
    ref_key = Path(args.ref).name.split("_2024_2025_2026")[0]
    groups = {}
    for path in sorted(RUNS.glob("*_2024_2025_2026*.jsonl")):
        if ".dryrun" in path.name:
            continue
        groups.setdefault(path.name.split("_2024_2025_2026")[0], []).append(path)
    rows = []
    for key, paths in groups.items():
        df = pd.concat([load(p) for p in paths])
        usage = df["usage"].map(lambda u: u or {})
        subj = df.groupby("subject")["correct"].mean() * 100
        row = describe(key)
        row.update({
            "정확도": df["correct"].mean() * 100,
            "코드결합": df["correct_code"].mean() * 100 if "correct_code" in df else float("nan"),
            "공법": subj.get("공법", float("nan")), "형사법": subj.get("형사법", float("nan")), "민사법": subj.get("민사법", float("nan")),
            "비용$": usage.map(lambda u: u.get("cost", 0)).sum(),
            "prompt tok": usage.map(lambda u: u.get("prompt_tokens", 0)).mean(),
            "compl tok": usage.map(lambda u: u.get("completion_tokens", 0)).mean(),
            "진행": f"{len(df)}/450" + ("" if len(df) >= 450 else " (진행 중)"),
        })
        if ref is not None and key != ref_key:
            w, l, p = mcnemar(ref, df)
            row["vs B1 (이김:짐)"], row["p"] = f"{w}:{l}", p
        else:
            row["vs B1 (이김:짐)"], row["p"] = "기준", float("nan")
        rows.append(row)
    cols = ["검색 단위", "임베딩 모델", "문서 수 (판례/조문)", "BM25 hybrid", "리랭커", "recency", "thinking", "투표", "비고",
            "정확도", "코드결합", "공법", "형사법", "민사법", "vs B1 (이김:짐)", "p", "비용$", "prompt tok", "compl tok", "진행", "코드"]
    t = pd.DataFrame(rows)[cols]
    pd.set_option("display.width", 400); pd.set_option("display.max_columns", 30)
    print(t.drop(columns=["코드", "prompt tok", "compl tok"]).round(2).to_string(index=False))

    def f(v):
        if isinstance(v, float):
            return "" if math.isnan(v) else (f"{v:.3f}" if v < 0.01 else f"{v:.2f}")
        return str(v)
    out = Path(args.out); out.parent.mkdir(exist_ok=True)
    lines = ["# 결과 테이블 (2024~2026 변호사시험 450문항, 완성 모델 Qwen 3.7 Flash)", "",
             f"기준선(McNemar 쌍대 비교): `{ref_key}`. 코드결합 = 모델이 쓴 지문별 O/X를 코드로 조합한 답(판단 불가 시 모델 답). "
             "비용은 450문항 1회 실행 OpenRouter 과금. 진행 중인 행은 처리된 문항까지의 수치.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
