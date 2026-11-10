"""헷갈린 문항만 여러 번 다시 풀어 다수결 (자기 일관성, self-consistency).

추론이 길었던 문항일수록 틀렸다(추론 토큰 사분위별 정확도 97 / 91 / 83 / 63%). 최종 결과에서 추론 토큰이 가장 긴 --top 비율의
문항만 같은 자료·같은 프롬프트로 --n번 더 풀고(temperature --temp), 원래 답과 함께 다수결로 정한다. 동률이면 원래 답.
문항은 정답을 보지 않고 추론 길이만으로 고른다.

- 2단계로 다시 푼 문항(routed)은 참조조문 + 원문 문서 1순위 + 원문 대조표까지 그대로 재현한다
- 1단계 문항은 지문별 자료 표시(context_tags)가 없으면 같은 검색 옵션으로 복원한다 (표시를 빼면 정확도가 떨어졌음)
- 표본은 하나 끝날 때마다 <결과>_vote.samples.jsonl에 저장한다. 끊기면 같은 명령으로 이어서 푼다
  답변 전문과 자료 목록도 함께 저장해, 지문 단위로 다시 모으는 실험(item_vote.py)에 쓴다
- 저장된 표본이 --n개보다 많으면(예: --n 8로 뽑은 표본을 --n 4로 다시 쓸 때) 문항 id로 고정한 무작위 n개를 쓴다 (pick 참고)

  python src/revote.py --from bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc
"""
import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from corpus import check_from, load_corpus
from llm import ask, require_key, source_note

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def cost_of(u):
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def reasoning_tokens(r):
    u = r.get("usage") or {}
    return (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("completion_tokens") or 0


def pick(got, n, key):
    """저장된 표본 중 n개를 고른다.

    표본 파일에는 표본이 끝난 순서대로 쌓여서, 추론이 짧게 끝난(더 자주 맞는) 표본이 앞에 몰린다.
    표본 8개로 확인했을 때 먼저 끝난 표본은 74%, 마지막 두 표본은 64%가 맞았고, 앞 4개로 투표하면 88.00%,
    뒤 4개로 하면 86.22%, 8개 중 4개를 고르는 70가지 평균은 86.68%였다. 그래서 앞에서 자르지 않고
    문항 id로 고정한 무작위 n개를 쓴다 (실행마다 같은 표본이 뽑힘).
    """
    return list(got) if len(got) <= n else random.Random(key).sample(list(got), n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", required=True, help="최종 결과 파일 이름 (outputs/<이름>.jsonl)")
    p.add_argument("--top", type=float, default=0.3, help="추론 토큰이 긴 순으로 다시 풀 문항 비율")
    p.add_argument("--n", type=int, default=4, help="문항당 추가로 풀 횟수 (원래 답 + n개로 다수결)")
    p.add_argument("--temp", type=float, default=0.6, help="추가 풀이 temperature (Qwen3 사고 모드 권장값)")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--retrievers", default="bm25,arctic-ko", help="자료 표시 복원용 검색 옵션 (1차와 같게)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--k-option", type=int, default=4)
    p.add_argument("--match-th", type=float, default=0.7)
    args = p.parse_args()
    args.src = check_from(args.src)
    require_key()

    run = load_jsonl(ROOT / "outputs" / f"{args.src}.jsonl")
    corpus = load_corpus()
    by_id = {d["id"]: d for d in corpus}
    picked = sorted(run, key=reasoning_tokens, reverse=True)[:round(len(run) * args.top)]
    print(f"추론 토큰 상위 {len(picked)}문항 다시 풀기 (그중 현재 오답 {sum(not r['correct'] for r in picked)}개, "
          f"추론 토큰 하한 {reasoning_tokens(picked[-1])})")

    # 1단계 문항의 지문별 자료 표시 복원
    tagged = {}
    need = [r for r in picked if "context_tags" not in r]
    if need:
        from pipeline import Pipeline
        from run import load_expansions
        exp = load_expansions(need, args.workers)  # 캐시에서 읽음
        # 원본 목록을 그대로 넘긴다: 코퍼스에 id 중복 조문이 2개 있어 by_id로 다시 만들면 문서 수가 달라져 임베딩 캐시를 못 찾음
        pipe = Pipeline(corpus, args.retrievers.split(","), None, 50, args.k, True, args.k_option)
        pipe.prefetch([(r["question"], exp.get(r["id"])) for r in need])
        for r in tqdm(need, desc="자료 표시 복원"):
            tagged[r["id"]] = {d["id"]: d for d in pipe.retrieve(r["question"], r["subject"], exp.get(r["id"]))}

    from sources import attach_sources, load_sources
    sources = load_sources()
    jobs = {}
    for r in picked:
        if "context_tags" in r:
            ctx = [{**by_id[i], "_for": list(t)} for i, t in zip(r["contexts"], r["context_tags"])]
        else:
            ctx = [tagged[r["id"]].get(i) or {**by_id[i], "_for": []} for i in r["contexts"]]
        note, refs = None, False
        if r.get("routed"):  # 2단계로 다시 푼 문항: 원문 문서는 이미 자료 맨 앞에 있고, 대조표·참조조문을 다시 붙인다
            ctx, rows = attach_sources(r["question"], ctx, sources.get(r["id"], {}), by_id, args.match_th, first=True)
            note, refs = (source_note(rows) if rows else None), True
        jobs[r["id"]] = (r["question"], ctx, note, refs)

    cache = ROOT / "outputs" / f"{args.src}_vote.samples.jsonl"
    samples = {}
    if cache.exists():
        for s in load_jsonl(cache):
            samples.setdefault(s["id"], []).append((s["pred"], s["usage"]))
    todo = [i for i in jobs for _ in range(max(0, args.n - len(samples.get(i, []))))]
    print(f"추가 풀이 {len(todo)}회 (이미 저장된 표본 {sum(len(v) for v in samples.values())}개)")

    def one(i):
        q, ctx, note, refs = jobs[i]
        pred, text, usage = ask(q, ctx, temperature=args.temp, style="aligned", note=note, refs=refs)
        return i, pred, text, usage

    with ThreadPoolExecutor(args.workers) as ex, open(cache, "a", encoding="utf-8") as f:
        futures = [ex.submit(one, i) for i in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="resample"):
            i, pred, text, usage = fut.result()
            samples.setdefault(i, []).append((pred, usage))
            row = {"id": i, "pred": pred, "usage": usage, "response": text, "contexts": [d["id"] for d in jobs[i][1]]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    results = []
    for r in run:
        if r["id"] not in jobs:
            results.append(r)
            continue
        got = pick(samples[r["id"]], args.n, r["id"])
        preds = [r["pred"]] + [x for x, _ in got]
        top = Counter(x for x in preds if x).most_common()
        new = r["pred"] if not top or (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]
        results.append({**r, "pred": new, "correct": new == r["answer"], "pre_vote_pred": r["pred"],
                        "revote": preds, "revote_usage": {"cost": sum(cost_of(u) for _, u in got)}})

    out = ROOT / "outputs" / f"{args.src}_vote{args.n}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sel = [r for r in results if r["id"] in jobs]
    fix = sum(r["correct"] and r["pre_vote_pred"] != r["answer"] for r in sel)
    broke = sum(not r["correct"] and r["pre_vote_pred"] == r["answer"] for r in sel)
    unanimous = sum(len(set(x for x in r["revote"] if x)) == 1 for r in sel)
    dev = [r for r in results if r["id"].startswith(("2024", "2025"))]
    test = [r for r in results if r["id"].startswith("2026")]
    acc = lambda rs: 100 * sum(r["correct"] for r in rs) / len(rs)
    print(f"\n다시 푼 {len(sel)}문항: 투표 전 {sum(r['pre_vote_pred'] == r['answer'] for r in sel)}개 정답 → "
          f"투표 후 {sum(r['correct'] for r in sel)}개 (고침 {fix} / 망침 {broke}) | {args.n + 1}표가 모두 같은 문항 {unanimous}개")
    print(f"[{args.src}_vote{args.n}] 정확도 {acc(results):.2f}% ({sum(r['correct'] for r in results)}/{len(results)}) | "
          f"dev {acc(dev):.2f}% | test {acc(test):.2f}% | 추가 비용 ${sum(cost_of(r.get('revote_usage')) for r in sel):.3f} → {out}")


if __name__ == "__main__":
    main()
