"""최종 시스템 4단계 결과표와 분석 (LLM·GPU 불필요, 몇 초).

  python src/report.py                    # 저장된 결과(results/final)로
  python src/report.py --dir outputs      # 다시 돌린 결과(outputs)로
  CORPUS=<태그> python src/report.py      # 변형 코퍼스 결과(outputs/c-<태그>_…)로. 저장된 결과에는 없으므로 기본 폴더가 outputs

1) 단계별 정확도: 전체 / 과목별 / dev(2024–25) / test(2026) / 직전 단계 대비 고침:망침(McNemar p) / 추가 비용
2) 4단계 다수결 분석: 5표가 얼마나 일치했는지와 그때의 정확도
3) 1단계 추론 길이 4분위별 정확도: 4단계가 '헷갈린 문항'을 고르는 근거
"""
import argparse
import gzip
import json
from collections import Counter
from math import comb
from pathlib import Path

from corpus import TAG, name_prefix

ROOT = Path(__file__).resolve().parent.parent
S1 = name_prefix() + "bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln"
STAGES = [
    ("검색 없음 (B0)", "b0"),
    ("1단계: 검색·문서 선택·근거 정렬", S1),
    ("2단계: 원문 빠진 문항 재풀이", f"{S1}_refs_sf70_rt"),
    ("3단계: 팩트체커", f"{S1}_refs_sf70_rt_fc"),
    ("4단계: 재풀이 투표 (최종)", f"{S1}_refs_sf70_rt_fc_vote4"),
]
SUBJECTS = ["공법", "형사법", "민사법"]


def load(folder, name):
    for path, opener in ((folder / f"{name}.jsonl", open), (folder / f"{name}.jsonl.gz", gzip.open)):
        if path.exists():
            with opener(path, "rt", encoding="utf-8") as f:
                return [json.loads(l) for l in f]
    return None


def cost_of(u):
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def stage_cost(i, rs):
    """그 단계에서 새로 든 API 비용."""
    if i <= 1:  # B0, 1단계: 모든 문항의 답변(+문서 선택)
        return sum(cost_of(r.get("usage")) + cost_of(r.get("select_usage")) for r in rs)
    if i == 2:  # 다시 푼 문항만
        return sum(cost_of(r.get("usage")) + cost_of(r.get("select_usage")) for r in rs if r.get("routed"))
    key = "factcheck_usage" if i == 3 else "revote_usage"
    return sum(cost_of(r.get(key)) for r in rs)


def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pct(rs):
    return 100 * sum(r["correct"] for r in rs) / max(1, len(rs))


def reasoning_tokens(r):
    u = r.get("usage") or {}
    return (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("completion_tokens") or 0


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="outputs" if TAG else "results/final",
                   help="결과 폴더 (.jsonl 또는 .jsonl.gz). 기본 results/final, CORPUS=<태그>면 outputs")
    args = p.parse_args()
    folder = ROOT / args.dir

    runs = [(label, name, load(folder, name)) for label, name in STAGES]
    if TAG and runs[0][2] is None:  # B0는 코퍼스를 안 쓰지만 CORPUS를 준 채 돌리면 c-<태그>_b0로 저장된다
        runs[0] = (*runs[0][:2], load(folder, name_prefix() + "b0"))
    print(f"## 1. 단계별 정확도 ({args.dir}{f', CORPUS={TAG}' if TAG else ''})\n")
    rows, prev, total = [], None, 0.0
    for i, (label, name, rs) in enumerate(runs):
        if rs is None:
            rows.append((label, "결과 파일 없음", "", "", "", "", ""))
            continue
        by = {r["id"]: r for r in rs}
        subj = " / ".join(f"{pct([r for r in rs if r['subject'] == s]):.1f}" for s in SUBJECTS)
        dev = [r for r in rs if r["id"].startswith(("2024", "2025"))]
        test = [r for r in rs if r["id"].startswith("2026")]
        if prev and i >= 2:  # 2–4단계는 바로 앞 단계와 비교
            fix = sum(r["correct"] and not prev[k]["correct"] for k, r in by.items())
            brk = sum(not r["correct"] and prev[k]["correct"] for k, r in by.items())
            vs = f"{fix} : {brk} (p={mcnemar_p(fix, brk):.2f})"
        else:
            vs = "–"
        c = stage_cost(i, rs)
        total += c if i >= 1 else 0
        rows.append((label, f"{pct(rs):.2f}% ({sum(r['correct'] for r in rs)})", subj,
                     f"{pct(dev):.2f}", f"{pct(test):.2f}", vs, f"${c:.2f}"))
        prev = by
    table(["단계", "정확도 (맞힌 수)", "공법 / 형사법 / 민사법", "dev", "test", "직전 단계 대비 고침 : 망침", "추가 비용"], rows)
    print(f"최종 시스템 1회 비용 (1–4단계 합): ${total:.2f}  (쿼리 확장은 data/processed/expansions.jsonl 캐시를 써서 0)\n")

    final = runs[-1][2]
    if final:
        voted = [r for r in final if r.get("revote")]
        print(f"## 2. 4단계 다수결 분석 (다시 푼 {len(voted)}문항, 원래 답 + 재풀이 4번 = 5표)\n")
        groups = {}
        for r in voted:
            top = Counter(x for x in r["revote"] if x).most_common()
            key = "-".join(str(n) for _, n in top) if top else "답 없음"  # 예: 5, 4-1, 3-2, 2-2-1
            groups.setdefault(key, []).append(r)
        rows = []
        for key in sorted(groups, key=lambda k: [-int(x) for x in k.split("-")] if k[0].isdigit() else [0]):
            g = groups[key]
            before = sum(r["pre_vote_pred"] == r["answer"] for r in g)
            rows.append((key, len(g), f"{100 * before / len(g):.1f}% ({before})", f"{pct(g):.1f}% ({sum(r['correct'] for r in g)})"))
        table(["표 분포 (최다-다음…)", "문항 수", "투표 전 정확도", "투표 후 정확도"], rows)
        fix = sum(r["correct"] and r["pre_vote_pred"] != r["answer"] for r in voted)
        brk = sum(not r["correct"] and r["pre_vote_pred"] == r["answer"] for r in voted)
        print(f"고침 {fix} / 망침 {brk}. 동률(예: 2-2-1)이면 원래 답을 유지함.\n")

    s1 = runs[1][2]
    if s1:
        print("## 3. 1단계 추론 길이 4분위별 정확도 (4단계 대상 선정 근거)\n")
        ordered = sorted(s1, key=reasoning_tokens)
        n, rows = len(ordered), []
        for q in range(4):
            g = ordered[q * n // 4:(q + 1) * n // 4]
            rows.append((f"{q + 1}분위 ({['가장 짧음', '', '', '가장 긺'][q]})".replace(" ()", ""),
                         f"{reasoning_tokens(g[0]):,}–{reasoning_tokens(g[-1]):,}", len(g), f"{pct(g):.1f}%"))
        table(["구간", "추론 토큰", "문항 수", "정확도"], rows)
        top = ordered[-round(n * 0.3):]
        print(f"4단계는 추론 토큰 상위 30% ({len(top)}문항, {reasoning_tokens(top[0]):,}토큰 이상)를 다시 풂. "
              f"이 묶음의 1단계 정확도 {pct(top):.1f}%. (최종 4단계는 3단계 결과 기준으로 고르므로 대상이 조금 다를 수 있음)")


if __name__ == "__main__":
    main()
