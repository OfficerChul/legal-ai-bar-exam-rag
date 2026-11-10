"""실험 실행기. 결과는 outputs/<이름>.jsonl 에 문항별로 저장하고 정확도를 출력한다.

검색(GPU)은 순차로 먼저 끝내고, LLM 호출만 병렬로 돌린다.

예)
  python src/run.py --limit 5                                   # B0 (검색 없음) 스모크 테스트
  python src/run.py --retrievers bm25                           # BM25만
  python src/run.py --retrievers kure                           # dense만
  python src/run.py --retrievers bm25,kure --reranker qwen3-4b  # 하이브리드 + 리랭커
  python src/run.py --retrievers bm25,kure --per-option --cite --expand
  python src/run.py --retrievers kure --retrieval-only          # LLM 호출 없이 검색 결과만 저장 (무료)
"""
import os

# Colab의 !python 출력은 진행 표시줄을 덮어쓰지 못해 갱신마다 줄이 쌓여 렉이 걸린다.
# tqdm은 import 시점에 환경변수를 읽으므로 다른 import보다 먼저 설정 (sentence-transformers 진행 표시줄에도 적용)
os.environ.setdefault("TQDM_MININTERVAL", "30")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from corpus import check_from, load_corpus, name_prefix
from llm import ask, expand, recheck_note, require_key, select_docs, source_note

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
EXPANSIONS = PROC / "expansions.jsonl"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_partial(path):
    """중간 저장 파일. 끊긴 순간 쓰다 만 마지막 줄은 버린다."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def cost_of(u):  # 교육용 키는 cost가 0으로 오고 실제 금액은 upstream_inference_cost에 있음
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def load_expansions(exam, workers):
    """쿼리 확장은 설정과 무관하므로 한 번 만들어 캐시한다 (1회 비용 약 $0.1~0.3)."""
    cache = {r["id"]: r["expansion"] for r in load_jsonl(EXPANSIONS)} if EXPANSIONS.exists() else {}
    todo = [it for it in exam if not cache.get(it["id"])]
    if todo:
        with ThreadPoolExecutor(workers) as ex:
            res = list(tqdm(ex.map(lambda it: expand(it["question"]), todo), total=len(todo), desc="expand"))
        print(f"쿼리 확장 비용 ${sum(cost_of(u) for _, u in res):.3f}")
        for it, (text, _) in zip(todo, res):
            cache[it["id"]] = text
        with open(EXPANSIONS, "w", encoding="utf-8") as f:
            for i, t in cache.items():
                f.write(json.dumps({"id": i, "expansion": t}, ensure_ascii=False) + "\n")
    return cache


def auto_name(a):
    if a.rematch_from:
        return f"{a.rematch_from}_src{round(a.match_th * 100)}" + ("_refs" if a.refs else "")
    if not a.retrievers:
        return "b0"
    parts = [a.retrievers.replace(",", "+")]
    if a.reranker:  # Hugging Face id(예: BAAI/bge-reranker-v2-m3)는 마지막 부분만 이름에 쓴다
        parts.append(f"rr-{a.reranker.split('/')[-1]}" + (f"-pool{a.rerank_pool}" if a.rerank_pool else ""))
    if a.item_reranker:  # 예: ysmeta/EVE-Rerank-1.0-Legal → irr-eve30, rerank-3 → irr-rerank3-30
        from rerank import is_voyage
        if is_voyage(a.item_reranker):
            parts.append(f"irr-{a.item_reranker.replace('-', '').replace('.', '')}-{a.item_cand}")
        else:
            alias = a.item_reranker if "/" not in a.item_reranker else a.item_reranker.split("/")[-1].split("-")[0].lower()
            parts.append(f"irr-{alias}{a.item_cand}")
    parts.append(f"k{a.k}" + (f"-ko{a.k_option}" if a.k_option else ""))
    parts += [flag for flag, on in (("opt", a.per_option), ("exp", a.expand), ("cite", a.cite),
                                    ("ecite", a.exp_cite), (f"st{a.statute_k}", a.statute_k)) if on]
    if a.select:
        parts.append(f"sel{a.select}")
    if a.solver != "ask":
        parts.append(a.solver)
    if a.prompt != "plain":
        parts.append({"aligned": "aln"}[a.prompt])
    if a.refs:
        parts.append("refs")
    if a.source_first:
        parts.append(f"sf{round(a.match_th * 100)}")
    if a.recheck_from:
        parts.append(f"rc{a.recheck_n}")
    if a.route_from:
        parts.append("rt")
    return "_".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retrievers", default="", help="쉼표 구분: bm25, kure, bge-m3, arctic-ko, kanana, qwen3-0.6b, qwen3-4b, e5-inst (비우면 B0)")
    p.add_argument("--reranker", default=None,
                   help="bge-v2-m3, bge-v2-m3-ko, qwen3-0.6b, qwen3-4b 또는 Hugging Face cross-encoder id (입력 512토큰)")
    p.add_argument("--cand", type=int, default=50, help="검색기별 후보 수 (리랭커 입력)")
    p.add_argument("--rerank-pool", type=int, default=0,
                   help="리랭커를 문제당 1회만: 쿼리별 후보를 모아 문제 전체 기준으로 점수 매겨 상위 N개 (0=쿼리마다 리랭크)")
    p.add_argument("--item-reranker", default=None,
                   help="지문별 쿼리만 리랭크: Hugging Face cross-encoder id(예: ysmeta/EVE-Rerank-1.0-Legal), "
                        "qwen3-0.6b/qwen3-4b 또는 MongoDB(Voyage) API rerank-3/rerank-3-lite (OpenRouter 키로 호출)")
    p.add_argument("--item-cand", type=int, default=30, help="지문별 리랭크 후보 수 (RRF 상위)")
    p.add_argument("--item-rerank-len", type=int, default=2048,
                   help="지문별 리랭커 입력 최대 토큰 (512면 원문 문장의 약 절반이 잘려 효과가 없었음)")
    p.add_argument("--k", type=int, default=5, help="문제 전체 쿼리로 LLM에 넘길 문서 수")
    p.add_argument("--per-option", action="store_true")
    p.add_argument("--k-option", type=int, default=None, help="지문별 쿼리당 문서 수 (기본 k//2)")
    p.add_argument("--expand", action="store_true")
    p.add_argument("--cite", action="store_true")
    p.add_argument("--exp-cite", action="store_true", help="쿼리 확장문에 나온 조문을 바로 첨부 (--expand 필요, 최대 6개)")
    p.add_argument("--statute-k", type=int, default=0,
                   help="조문만 따로 검색해 보장할 개수: 문제·확장 쿼리마다 N개, 지문마다 1개 (0=끔)")
    p.add_argument("--solver", default="ask", choices=["ask", "item"],
                   help="ask: 한 번에 정답 번호 / item: 지문별 ○× 판정 후 코드가 선지 선택 (agent.py, 호출 약 5배)")
    p.add_argument("--select", type=int, default=0,
                   help="넓게 검색한 후보에서 Qwen이 필요한 자료를 최대 N개 고른 뒤 답함 (문제당 호출 2회, GPU 불필요). "
                        "--k 10 --k-option 4와 함께 쓸 것")
    p.add_argument("--prompt", default="plain", choices=["plain", "aligned"],
                   help="aligned: 지문별 관련 자료 표시 + 지문마다 근거 인용→대조→판정 + 반대의견 표시 (llm.py)")
    p.add_argument("--recheck-from", default=None,
                   help="이 결과 파일(1차 풀이)에서 첨부 원문 근거가 없는 지문만 골라, 그 지문의 다음 순위 자료를 더해 다시 푼다. "
                        "1차와 같은 검색 옵션으로 실행할 것 (--prompt aligned 응답 전용)")
    p.add_argument("--recheck-n", type=int, default=3, help="근거 없는 지문마다 추가할 자료 수")
    p.add_argument("--rematch-from", default=None,
                   help="이 결과 파일(1차 풀이)의 자료를 그대로 쓰되, 지문과 거의 같은 원문 문장(sources.py)이 있는 문항만 "
                        "'원문 대비 바뀐 표현'을 보여 주고 다시 푼다. 1차에 context_tags가 없으면 1차와 같은 검색 옵션으로 실행할 것")
    p.add_argument("--match-th", type=float, default=0.7, help="원문 대조에 쓸 최소 포함도 (지문 글자 2-gram 중 원문 문장에 있는 비율)")
    p.add_argument("--refs", action="store_true",
                   help="판례마다 참조조문을 보여 주고(문서 선택·답변 모두) '근거 법률이 다르면 쓰지 말 것' 규칙을 더한다 (--prompt aligned)")
    p.add_argument("--source-first", action="store_true",
                   help="1차 풀이부터 지문과 거의 같은 원문 문장(포함도 --match-th 이상)의 문서를 자료 맨 앞에 넣고 원문 대조표를 보여 준다. "
                        "문서 선택(--select)을 거치지 않고 항상 들어간다 (--prompt aligned)")
    p.add_argument("--route-from", default=None,
                   help="2단계 풀이: 이 결과 파일(1차)에서 포함도 --match-th 이상의 원문 문서가 1차 자료에 없던 문항만 "
                        "지금 옵션으로 검색부터 다시 풀고, 나머지는 1차 답을 그대로 쓴다 (예: --refs --source-first와 함께)")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="앞에서 N문항만 (0=전체 450)")
    p.add_argument("--workers", type=int, default=32, help="동시 API 요청 수. 답 파싱 실패가 늘면 줄일 것")
    p.add_argument("--name", default=None)
    p.add_argument("--force", action="store_true", help="결과 파일이 있어도 다시 실행")
    args = p.parse_args()

    if not args.retrieval_only:
        require_key()
    if args.rematch_from or args.refs or args.source_first:
        args.prompt = "aligned"
    exam = load_jsonl(PROC / "exam.jsonl")
    if args.limit:
        exam = exam[: args.limit]
    # CORPUS=<태그>면 c-<태그>_ 없이 준 이름에도 붙여서 같은 코퍼스 결과를 읽는다
    args.rematch_from, args.route_from, args.recheck_from = (
        check_from(n) for n in (args.rematch_from, args.route_from, args.recheck_from))
    # 변형 코퍼스(CORPUS=<태그>)면 이름 앞에 c-<태그>_. --rematch-from 이름은 이전 결과 이름에 이미 붙어 있다
    name = args.name or ("" if args.rematch_from else name_prefix()) + auto_name(args)

    # Colab이 끊겨 셀을 다시 돌려도 끝난 실험은 다시 돌리지 않는다 (시간·API 비용 절약)
    done = ROOT / "outputs" / (f"{name}.retrieval.jsonl" if args.retrieval_only else f"{name}.jsonl")
    if done.exists() and not args.force:
        print(f"[{name}] 이미 결과가 있어 건너뜀 (다시 돌리려면 --force) → {done}")
        return

    out = ROOT / "outputs" / f"{name}.jsonl"
    out.parent.mkdir(exist_ok=True)

    # 문제마다 끝나는 즉시 .partial.jsonl에 저장한다. 중간에 끊겨도 같은 명령을 다시 실행하면 끝난 문제는 건너뛰고 이어서 푼다
    partial = out.with_suffix(".partial.jsonl")
    finished = {}
    if partial.exists() and not args.retrieval_only:
        if args.force:
            partial.unlink()
        else:
            finished = {r["id"]: r for r in load_partial(partial)}
            print(f"[{name}] 이전 실행에서 {len(finished)}문항을 이미 풀었음 → 나머지만 풉니다")
    todo = exam if args.retrieval_only else [it for it in exam if it["id"] not in finished]

    if args.rematch_from or args.source_first or args.route_from:
        from sources import attach_sources, load_sources
        sources = load_sources()
        by_id = {d["id"]: d for d in load_corpus()}

    # --route-from: 원문 문서(포함도 match_th 이상)가 1차 자료에 없던 문항만 다시 푼다. 정답 여부는 보지 않는다
    routed = None
    if args.route_from:
        route_prev = {r["id"]: r for r in load_jsonl(ROOT / "outputs" / f"{args.route_from}.jsonl")}
        routed = {i for i, r in route_prev.items()
                  if any(s["sim"] >= args.match_th and s["doc"] not in r["contexts"] for s in sources.get(i, {}).values())}
        print(f"[2단계] 원문 문서가 1차 자료에 없던 문항 {len(routed)}개만 다시 풂 "
              f"(그중 1차 오답 {sum(not route_prev[i]['correct'] for i in routed)}개), 나머지는 1차 답 사용")
    need = [it for it in todo if routed is None or it["id"] in routed]

    contexts = {it["id"]: [] for it in todo}
    if args.retrievers and need:
        from pipeline import Pipeline
        item_rr = None
        if args.item_reranker:  # 리랭커 점검(eval_rerank.py)에서 검증한 구현을 그대로 쓴다
            from rerank import QWEN3, VoyageReranker, is_voyage
            if is_voyage(args.item_reranker):
                item_rr = VoyageReranker(args.item_reranker)
            else:
                from eval_rerank import CrossEncoder, Qwen3LastToken
                item_rr = (Qwen3LastToken if args.item_reranker in QWEN3 else CrossEncoder)(
                    args.item_reranker, max_len=args.item_rerank_len, batch_size=4)
        pipe = Pipeline(load_corpus(), args.retrievers.split(","), args.reranker,
                        args.cand, args.k, args.per_option, args.k_option, args.cite,
                        args.exp_cite, args.statute_k, args.rerank_pool,
                        item_reranker=item_rr, item_cand=args.item_cand)
        exp = load_expansions(need, args.workers) if args.expand else {}
        pipe.prefetch([(it["question"], exp.get(it["id"])) for it in need])
        api_rr = [r for r in (pipe.reranker, item_rr) if hasattr(r, "prefetch")]
        if api_rr:  # API 리랭커: 리랭크할 (검색어, 후보)를 먼저 모아 병렬로 점수를 받아 둔다. 후보는 RRF 순위라 점수와 무관
            for r in api_rr:
                r.start_recording()
            for it in tqdm(need, desc="collect"):
                pipe.retrieve(it["question"], it["subject"], exp.get(it["id"]))
            for r in api_rr:
                r.prefetch(r.stop_recording())
        for it in tqdm(need, desc="retrieve"):
            contexts[it["id"]] = pipe.retrieve(it["question"], it["subject"], exp.get(it["id"]))

    if args.recheck_from:
        from agent import parse
        from verify import blocks, check_item
        prev = {r["id"]: r for r in load_jsonl(ROOT / "outputs" / f"{args.recheck_from}.jsonl")}
        depth = (args.k_option or max(1, args.k // 2)) + args.recheck_n + 5  # 1차 첨부분을 빼고도 n개가 남도록
        item_cands = {it["id"]: pipe.item_candidates(it["question"], it["subject"], depth)
                      for it in tqdm(todo, desc="item-candidates")}

    if args.rematch_from:
        prev = {r["id"]: r for r in load_jsonl(ROOT / "outputs" / f"{args.rematch_from}.jsonl")}
        if not args.retrievers and any("context_tags" not in prev[it["id"]] for it in todo):
            raise SystemExit("1차 결과에 context_tags가 없습니다. 1차와 같은 검색 옵션(--retrievers 등)을 함께 주세요")

    def rematch(it):
        """1차와 같은 자료 + 원문 문서를 넣고 '원문 대조'를 보여 주며 다시 푼다. 원문을 못 찾은 문항은 1차 결과 그대로."""
        r1 = prev[it["id"]]
        if "context_tags" in r1:
            ctx = [{**by_id[i], "_for": list(t)} for i, t in zip(r1["contexts"], r1["context_tags"])]
        else:  # 같은 검색 옵션이면 1차와 같은 후보·지문 태그가 복원된다
            tagged = {d["id"]: d for d in contexts[it["id"]]}
            ctx = [tagged.get(i) or {**by_id[i], "_for": []} for i in r1["contexts"]]
        ctx2, rows = attach_sources(it["question"], ctx, sources.get(it["id"], {}), by_id, args.match_th)
        if not rows:
            return {**r1, "context_tags": [d.get("_for", []) for d in ctx], "rematch": []}
        pred, text, usage = ask(it["question"], ctx2, style="aligned", note=source_note(rows), refs=args.refs)
        pred = pred or r1["pred"]
        return {**r1, "pred": pred, "correct": pred == it["answer"],
                "contexts": [d["id"] for d in ctx2], "context_tags": [d.get("_for", []) for d in ctx2],
                "response": text, "rematch": [r[0] for r in rows], "rematch_usage": usage,
                "pass1_pred": r1["pred"], "pass1_response": r1["response"]}

    def recheck(it):
        """1차 응답에서 원문 근거가 없는 지문만 추가 자료를 붙여 다시 푼다. 근거가 다 있으면 1차 결과를 그대로 쓴다."""
        r1 = prev[it["id"]]
        tagged = {d["id"]: d for d in contexts[it["id"]]}  # 같은 검색 옵션이면 1차와 같은 후보·지문 태그가 복원된다
        ctx = [tagged.get(i) or {**pipe.by_id[i], "_for": []} for i in r1["contexts"]]
        parsed = parse(it["question"])
        if not parsed:
            return {**r1, "recheck": []}
        bl = blocks(r1["response"])
        weak = [lab for lab in parsed["items"] if lab not in bl or check_item(bl[lab], ctx)[0] != "원문 일치"]
        if not weak:
            return {**r1, "recheck": []}
        have = {d["id"] for d in ctx}
        extras = []
        for lab in weak:
            new = [d for d in item_cands[it["id"]].get(lab, []) if d["id"] not in have][:args.recheck_n]
            have |= {d["id"] for d in new}
            extras += new
        ctx2 = ctx + extras
        pred, text, usage = ask(it["question"], ctx2, style=args.prompt, note=recheck_note(weak))
        pred = pred or r1["pred"]
        return {**r1, "pred": pred, "correct": pred == it["answer"],
                "contexts": [d["id"] for d in ctx2], "context_tags": [d.get("_for", []) for d in ctx2],
                "response": text, "recheck": weak, "recheck_usage": usage,
                "pass1_pred": r1["pred"], "pass1_response": r1["response"]}

    if args.retrieval_only:
        with open(out.with_suffix(".retrieval.jsonl"), "w", encoding="utf-8") as f:
            for it in exam:
                f.write(json.dumps({"id": it["id"], "contexts": [d["id"] for d in contexts[it["id"]]]},
                                   ensure_ascii=False) + "\n")
        print(f"검색 결과만 저장 → {out.with_suffix('.retrieval.jsonl')}")
        return

    if args.solver == "item":
        from agent import solve as solve_items

    def solve(it):
        if args.recheck_from:
            return recheck(it)
        if args.rematch_from:
            return rematch(it)
        if routed is not None and it["id"] not in routed:
            return {**route_prev[it["id"]], "routed": False}
        ctx = contexts[it["id"]]
        extra = {"routed": True, "pass1_pred": route_prev[it["id"]]["pred"]} if routed is not None else {}
        if args.select and ctx:
            pool = ctx
            ctx, sel_text, sel_usage = select_docs(it["question"], pool, args.select, refs=args.refs)
            extra.update({"pool": [d["id"] for d in pool], "select_response": sel_text, "select_usage": sel_usage})
        note = None
        if args.source_first:  # 문서 선택 뒤에 넣어 원문 문서가 선택에서 빠지지 않게 한다
            ctx, rows = attach_sources(it["question"], ctx, sources.get(it["id"], {}), by_id, args.match_th, first=True)
            note = source_note(rows) if rows else None
            extra["source_first"] = [r[0] for r in rows]
        if args.solver == "item":
            pred, text, usage = solve_items(it["question"], ctx)
        else:
            pred, text, usage = ask(it["question"], ctx or None, style=args.prompt, note=note, refs=args.refs)
        # context_tags: 문서마다 어느 쿼리(문제·쟁점·지문)로 찾았는지. 같은 문서·같은 프롬프트로 다시 풀 때 필요
        # (태그 없이 근거 정렬 프롬프트로 다시 풀었더니 불확실 문항 80개에서 65 → 58개로 떨어졌음)
        return {**it, "pred": pred, "correct": pred == it["answer"],
                "contexts": [d["id"] for d in ctx], "context_tags": [d.get("_for", []) for d in ctx],
                "response": text, "usage": usage, **extra}

    # 끝나는 순서대로 받는다 (순서대로 받으면 느린 문제 하나에 진행 표시줄이 멈춘 것처럼 보였음)
    with ThreadPoolExecutor(args.workers) as ex, open(partial, "a", encoding="utf-8") as f:
        futures = [ex.submit(solve, it) for it in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="answer"):
            r = fut.result()
            finished[r["id"]] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()

    results = [finished[it["id"]] for it in exam]
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    partial.unlink()

    n_ok = sum(r["correct"] for r in results)
    print(f"\n[{name}] 정확도 {n_ok / len(results):.2%} ({n_ok}/{len(results)}), "
          f"비용 ${sum(cost_of(r['usage']) + cost_of(r.get('select_usage')) + cost_of(r.get('recheck_usage')) + cost_of(r.get('rematch_usage')) for r in results):.3f}"
          f"{' (1차 풀이 포함)' if args.recheck_from or args.rematch_from or args.route_from else ''}, "
          f"평균 문서 {sum(len(r['contexts']) for r in results) / len(results):.1f}개")
    for subj in ["공법", "형사법", "민사법"]:
        rs = [r for r in results if r["subject"] == subj]
        if rs:
            print(f"  {subj}: {sum(r['correct'] for r in rs) / len(rs):.2%} ({len(rs)}문항)")
    print(f"  답 파싱 실패: {sum(r['pred'] is None for r in results)}건  → {out}")
    if args.rematch_from:
        re_ = [r for r in results if r.get("rematch")]
        fix = sum(r["correct"] and r["pass1_pred"] != r["answer"] for r in re_)
        broke = sum(not r["correct"] and r["pass1_pred"] == r["answer"] for r in re_)
        print(f"  원문 대조로 다시 푼 문항 {len(re_)}개: 고친 {fix} / 망친 {broke}")
    if args.route_from:
        re_ = [r for r in results if r.get("routed")]
        fix = sum(r["correct"] and r["pass1_pred"] != r["answer"] for r in re_)
        broke = sum(not r["correct"] and r["pass1_pred"] == r["answer"] for r in re_)
        print(f"  2단계로 다시 푼 문항 {len(re_)}개: 고친 {fix} / 망친 {broke} "
              f"(이번 실행 비용 ${sum(cost_of(r['usage']) + cost_of(r.get('select_usage')) for r in re_):.3f})")


if __name__ == "__main__":
    main()
