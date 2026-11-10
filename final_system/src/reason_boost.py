"""이유 보강: 판결 이유 발췌를 더해 근거가 약한 문항만 다시 푼다.

reasons.py로 찾은 판결 이유 문단(reason_hits_<과목>.jsonl)을 쓴다. 최종 결과에서
  - 모델이 첨부 원문을 그대로 인용하지 못한 지문(원문 불일치·인용문 없음·근거 없음 명시)이 있고
  - 그 지문의 이유 문단 점수가 --th 이상인 문항만
최종 시스템과 같은 자료(+ 2단계 문항은 참조조문·원문 대조표)에 이유 발췌를 지문당 최대 --per-item개 더해 한 번 다시 푼다.
원문을 그대로 인용한 지문은 95%가 맞아 건드리지 않는다. 정답은 보지 않는다.

결과는 두 파일: <원본>_rb70_<과목> (다시 푼 답으로 모두 교체), <원본>_rb70q_<과목> (답이 바뀐 경우 이유 발췌를 그대로 인용했을 때만 교체).
과목을 셋 다 주면 <과목> 자리는 all. 어느 쪽을 쓸지는 dev(2024~25)로 정한다. --dry-run이면 대상 수만 센다.
다시 푼 답은 <원본>_rb70p2.samples.jsonl에 하나씩 저장해, 끊기거나 과목을 늘려 다시 실행해도 이미 푼 문항은 다시 사지 않는다.

틀린 공법 지문 30개의 이유 1위 문단을 직접 읽어 보니 진짜 근거 10, 일부 관련 8, 무관 10, 오해 유발 1이었고
진짜 근거는 대부분 점수 0.65 이상, 무관한 문단도 0.69까지 있어 기본 기준을 0.70으로 잡았다.

  python src/reason_boost.py --from bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc_vote4 --subject 공법
  python src/reason_boost.py --from bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc_vote4 --subject 공법,형사법,민사법
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from corpus import check_from, load_corpus
from llm import ask, source_note

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SUBJECTS = ("공법", "형사법", "민사법")
WEAK = ("원문 불일치", "인용문 없음", "근거 없음 명시")
NOTE = ("[판결 이유 발췌 안내] '판결 이유 발췌'로 표시된 자료는 판결요지가 아니라 판결·결정 이유의 일부입니다. "
        "원심 판단, 당사자 주장, 반대의견이 섞여 있을 수 있으니 대법원·헌법재판소가 직접 판단한 부분인지 확인한 뒤 근거로 쓰세요.\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def cost_of(u):
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", required=True, help="최종 결과 파일 이름 (outputs/<이름>.jsonl)")
    p.add_argument("--subject", default="공법", help="쉼표 구분 (예: 공법,형사법,민사법). 이유 검색 결과가 있는 과목만")
    p.add_argument("--th", type=float, default=0.70, help="이유 문단 최소 점수 (arctic-ko 코사인 유사도)")
    p.add_argument("--per-item", type=int, default=2, help="지문당 붙일 이유 문단 수")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--retrievers", default="bm25,arctic-ko", help="자료 표시 복원용 검색 옵션 (1차와 같게)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--k-option", type=int, default=4)
    p.add_argument("--match-th", type=float, default=0.7)
    p.add_argument("--dry-run", action="store_true", help="대상 수만 세고 끝냄 (API 호출 없음)")
    args = p.parse_args()
    args.src = check_from(args.src)

    from agent import parse
    from verify import DOC_REF, blocks, check_item
    subjects = [s.strip() for s in args.subject.split(",") if s.strip()]
    assert all(s in SUBJECTS for s in subjects), f"과목은 {SUBJECTS} 중에서"
    run = load_jsonl(ROOT / "outputs" / f"{args.src}.jsonl")
    corpus = load_corpus()
    by_id = {d["id"]: d for d in corpus}
    hits = {}
    for s in subjects:
        path = PROC / f"reason_hits_{s}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} 없음 — 먼저 python src/reasons.py --subject {s}")
        hits.update({r["id"]: r["items"] for r in load_jsonl(path)})

    # 대상: 근거가 약한 지문 + 점수 기준을 넘는 이유 문단
    targets = {}
    for r in run:
        if r["subject"] not in subjects or r["id"] not in hits:
            continue
        parsed = parse(r["question"])
        if not parsed:
            continue
        docs = [by_id[i] for i in r["contexts"] if i in by_id]
        bl = blocks(r["response"])
        add = {}
        for lab in parsed["items"]:
            kind = check_item(bl[lab], docs)[0] if lab in bl else "블록 없음"
            if kind in WEAK or kind == "블록 없음":
                good = [h for h in hits[r["id"]].get(lab, []) if h["score"] >= args.th][:args.per_item]
                if good:
                    add[lab] = good
        if add:
            targets[r["id"]] = add
    subj_of = {r["id"]: r["subject"] for r in run}
    for s in subjects:
        ids = [i for i in targets if subj_of[i] == s]
        print(f"[이유 보강] {s} {sum(r['subject'] == s for r in run)}문항 중 {len(ids)}개 다시 풂 "
              f"(그중 현재 오답 {sum(not r['correct'] for r in run if r['id'] in ids)}개, "
              f"붙일 이유 문단 {sum(len(v) for i in ids for v in targets[i].values())}개)")
    if args.dry_run or not targets:
        return

    # 1단계 문항의 지문별 자료 표시 복원
    tagged = {}
    need = [r for r in run if r["id"] in targets and "context_tags" not in r]
    if need:
        from pipeline import Pipeline
        from run import load_expansions
        exp = load_expansions(need, args.workers)
        # 원본 목록을 그대로 넘긴다: 코퍼스에 id 중복 조문이 있어 by_id로 다시 만들면 임베딩 캐시를 못 찾음
        pipe = Pipeline(corpus, args.retrievers.split(","), None, 50, args.k, True, args.k_option)
        pipe.prefetch([(r["question"], exp.get(r["id"])) for r in need])
        for r in tqdm(need, desc="자료 표시 복원"):
            tagged[r["id"]] = {d["id"]: d for d in pipe.retrieve(r["question"], r["subject"], exp.get(r["id"]))}

    from sources import attach_sources, load_sources
    sources = load_sources()
    jobs = {}
    for r in run:
        if r["id"] not in targets:
            continue
        if "context_tags" in r:
            ctx = [{**by_id[i], "_for": list(t)} for i, t in zip(r["contexts"], r["context_tags"])]
        else:
            ctx = [{**(tagged[r["id"]].get(i) or {**by_id[i], "_for": []})} for i in r["contexts"]]
            for d in ctx:
                d["_for"] = list(d.get("_for") or [])
        note, refs = NOTE, False
        if r.get("routed"):  # 2단계로 다시 푼 문항: 원문 대조표·참조조문도 그대로
            ctx, rows = attach_sources(r["question"], ctx, sources.get(r["id"], {}), by_id, args.match_th, first=True)
            note, refs = (source_note(rows) if rows else "") + NOTE, True
        seen = {d["id"] for d in ctx}
        for lab, hs in targets[r["id"]].items():
            for h in hs:
                if h["doc"] in seen:  # 다른 지문에서 이미 붙인 문단이면 지문 표시만 더한다
                    next(d for d in ctx if d["id"] == h["doc"])["_for"].append(lab)
                    continue
                seen.add(h["doc"])
                ctx.append({"id": h["doc"], "source": "판결 이유 발췌", "title": h["title"], "issue": "",
                            "text": h["text"], "refs": "", "_for": [lab]})
        jobs[r["id"]] = (r["question"], ctx, note, refs)

    # 이미 푼 문항은 저장된 답을 쓴다 (같은 자료일 때만)
    cache = ROOT / "outputs" / f"{args.src}_rb{round(args.th * 100)}p{args.per_item}.samples.jsonl"
    done = {}
    if cache.exists():
        for s in load_jsonl(cache):
            if s["id"] in jobs and s["ctx"] == [d["id"] for d in jobs[s["id"]][1]]:
                done[s["id"]] = (s["pred"], s["text"], s["usage"], jobs[s["id"]][1])
    todo = [i for i in jobs if i not in done]
    print(f"다시 풀 문항 {len(todo)}개 (저장된 답 재사용 {len(done)}개)")

    def one(i):
        q, ctx, note, refs = jobs[i]
        pred, text, usage = ask(q, ctx, style="aligned", note=note, refs=refs)
        return i, pred, text, usage, ctx

    with ThreadPoolExecutor(args.workers) as ex, open(cache, "a", encoding="utf-8") as f:
        futures = [ex.submit(one, i) for i in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="reason-boost"):
            i, pred, text, usage, ctx = fut.result()
            done[i] = (pred, text, usage, ctx)
            f.write(json.dumps({"id": i, "pred": pred, "text": text, "usage": usage, "ctx": [d["id"] for d in ctx]},
                               ensure_ascii=False) + "\n")
            f.flush()

    # 새 응답에서 보강 대상 지문이 이유 발췌를 '그대로' 인용했는지 (verify.check_item의 원문 일치 + 인용 번호가 이유 발췌)
    def grounded(text, ctx, labs):
        bl, hit = blocks(text), []
        for lab in labs:
            if lab not in bl:
                continue
            nums = [int(n) for n in DOC_REF.findall(bl[lab].split("대조")[0])]
            if check_item(bl[lab], ctx)[0] == "원문 일치" and any(
                    1 <= n <= len(ctx) and ctx[n - 1]["source"] == "판결 이유 발췌" for n in nums):
                hit.append(lab)
        return hit

    # 두 가지로 저장: rbNN = 다시 푼 답으로 모두 교체 / rbNNq = 답이 바뀐 경우 이유 발췌를 그대로 인용한 지문이 있을 때만 교체
    # (팩트체크와 같은 '인용이 실제로 있어야 바꾼다' 원칙. 앞 단계(팩트체크·재투표)가 고친 답을 한 번의 재풀이로 덮어쓰는 위험을 줄인다)
    tag = f"rb{round(args.th * 100)}"
    stag = "all" if set(subjects) == set(SUBJECTS) else "-".join(subjects)
    acc = lambda rs: 100 * sum(r["correct"] for r in rs) / len(rs)
    for name, gate in ((f"{tag}_{stag}", False), (f"{tag}q_{stag}", True)):
        results = []
        for r in run:
            if r["id"] not in done:
                results.append(r)
                continue
            pred, text, usage, ctx = done[r["id"]]
            cited = grounded(text, ctx, targets[r["id"]])
            keep = pred is None or (gate and pred != r["pred"] and not cited)
            new = r["pred"] if keep else pred
            rec = {**r, "pred": new, "correct": new == r["answer"], "pre_rb_pred": r["pred"], "rb_pred": pred,
                   "rb_cited": cited, "rb_contexts": [d["id"] for d in ctx],
                   "rb_context_tags": [d.get("_for", []) for d in ctx], "rb_response": text,
                   "reason_boost": {lab: [h["doc"] for h in hs] for lab, hs in targets[r["id"]].items()},
                   "boost_usage": usage}
            if not keep:  # 답을 낸 자료·응답을 근거 확인용으로 그대로 남긴다
                rec.update(contexts=rec["rb_contexts"], context_tags=rec["rb_context_tags"], response=text)
            results.append(rec)
        out = ROOT / "outputs" / f"{args.src}_{name}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        sel = [r for r in results if r["id"] in done]
        if not gate:
            print(f"\n다시 푼 {len(sel)}문항: 답이 바뀐 문항 {sum(r['rb_pred'] and r['rb_pred'] != r['pre_rb_pred'] for r in sel)}개, "
                  f"이유 발췌를 그대로 인용한 문항 {sum(bool(r['rb_cited']) for r in sel)}개")
        per = []
        for s in subjects:
            ss = [r for r in sel if r["subject"] == s]
            fix = sum(r["correct"] and r["pre_rb_pred"] != r["answer"] for r in ss)
            broke = sum(not r["correct"] and r["pre_rb_pred"] == r["answer"] for r in ss)
            per.append(f"{s} 고침 {fix}/망침 {broke} → {acc([r for r in results if r['subject'] == s]):.2f}%")
        dev = [r for r in results if r["id"].startswith(("2024", "2025"))]
        test = [r for r in results if r["id"].startswith("2026")]
        print(f"[{args.src}_{name}] {'인용 조건부 교체' if gate else '모두 교체'}: {' | '.join(per)}")
        print(f"   정확도 {acc(results):.2f}% ({sum(r['correct'] for r in results)}/{len(results)}) | "
              f"dev {acc(dev):.2f}% | test {acc(test):.2f}%")
    print(f"추가 비용 ${sum(cost_of(u) for _, _, u, _ in done.values()):.3f}")


if __name__ == "__main__":
    main()
