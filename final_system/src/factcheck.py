"""팩트체커 (검증 루프): 최종 결과에서 근거가 약한 지문만 근거 자료로 다시 판정한다.

1) 코드 검사 (verify.check_item): 지문별 판정의 근거 인용이 첨부 원문에 글자 그대로 있는지 본다.
   '원문 불일치'(인용이 원문과 다름) · '인용문 없음' · '근거 없음 명시' 지문만 대상 (원문 일치 지문은 95%가 맞아 건드리지 않음)
2) 근거 자료: 원문 문장 문서(sources.py, 포함도 --src-th 이상) + 모델이 인용한 첨부 문서 + 그 지문으로 찾은 문서 (최대 3개).
   자료가 없으면 검증하지 않는다 (기억으로 다시 풀면 잡음만 늘기 때문)
3) 검증자(Qwen) 호출: 그 지문과 자료만 주고 '인용 → 대조 → ○ / × / 확인 불가'
4) 판정 뒤집기: 검증자가 ○/×를 냈고, 그 인용이 자료에 글자 그대로 있고(코드 확인), 원래 판정과 다를 때만
5) 선지 다시 계산 (agent.parse의 선지 조건): 판정과 정확히 맞는 선지가 하나일 때만 답을 바꾼다

  python src/factcheck.py --from bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt
  python src/factcheck.py --from <결과 파일 이름> --dry-run     # 호출 없이 대상 지문 수만
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from agent import parse
from corpus import check_from, item_sources_path, load_corpus
from verify import DOC_REF, QUOTE, blocks, check_item, norm

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
WEAK = ("원문 불일치", "인용문 없음", "근거 없음 명시")

SYSTEM = (
    "당신은 변호사시험 지문의 정오를 주어진 근거 자료로만 검증하는 검증자입니다. [근거 자료] 밖의 기억으로 판단하지 마세요.\n"
    "다음 형식으로 답하세요.\n"
    "- 인용: 지문과 직접 관련된 문장을 자료에서 원문 그대로 \"…\" 안에 인용 (관련 문장이 없으면 '없음')\n"
    "- 대조: 지문과 인용 문장의 주체·요건·결론(적극/소극)·원칙과 예외·기간과 숫자·한정어가 같은지 비교\n"
    "- 판정: ○(옳음) / ×(옳지 않음) / 확인 불가 — 자료로 직접 확인되지 않으면 반드시 '확인 불가'\n"
    "【판례 결론 아님】 표시가 붙은 반대·별개의견은 판례의 결론이 아닙니다. "
    "판례의 참조조문 법률이 지문이 다루는 법률·제도와 다르면 같은 용어가 나와도 다른 법리입니다."
)
CHECK = re.compile(r"판정\s*[:：]\s*\**\s*(○|×|O|X|확인\s*불가)")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def cost_of(u):
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def evidence(r, lab, block, src_item, by_id, src_th):
    """검증 자료: 원문 문장 문서 → 모델이 근거로 든 첨부 문서 → 그 지문으로 찾은 첨부 문서 (최대 3개)."""
    ids = []
    if src_item and src_item["sim"] >= src_th and src_item["doc"] in by_id:
        ids.append(src_item["doc"])
    for n in map(int, DOC_REF.findall(block.split("대조")[0])):
        if 1 <= n <= len(r["contexts"]):
            ids.append(r["contexts"][n - 1])
    for i, tags in zip(r["contexts"], r.get("context_tags") or []):
        if lab in tags:
            ids.append(i)
    return [by_id[i] for i in dict.fromkeys(ids) if i in by_id][:3]


def prompt(stem, lab, text, docs):
    from llm import DISSENT, _refs
    lines = ["[근거 자료]"]
    for n, d in enumerate(docs, 1):
        ref = f"\n참조조문: {_refs(d)}" if d.get("refs") else ""
        body = DISSENT.sub(lambda m: "【판례 결론 아님】" + m.group(0), d["text"])
        lines.append(f"({n}) [{d['source']}] {d['title']}{ref}\n{body}")
    return "\n".join(lines) + f"\n\n[문제 발문]\n{stem[:1500]}\n\n[검증할 지문]\n{lab}. {text}"


def quote_ok(out, docs):
    """검증자의 인용이 자료에 글자 그대로 있는지 (… 로 줄인 인용은 조각별로)."""
    quotes = QUOTE.findall(out.split("대조")[0])
    hay = norm(" ".join(d["text"] for d in docs))
    parts = [norm(p) for q in quotes for p in re.split(r"…|\.\.\.|\(중략\)", q)]
    parts = [p for p in parts if len(p) >= 8]
    return bool(parts) and all(p in hay for p in parts)


def check(job, retries=3):
    from llm import MODEL, client
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=6000,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": job["prompt"]}],
                extra_body={"usage": {"include": True}},
            )
            out = res.choices[0].message.content or ""
            m = CHECK.findall(out)
            if m or attempt == retries - 1:
                v = None if not m or "불가" in m[-1] else m[-1] in ("○", "O")
                return job, v, out, (res.usage.model_dump() if res.usage else {})
        except Exception as e:
            out = f"ERROR: {e}"
            time.sleep(2 ** attempt)
    return job, None, out, {}


def consistent(parsed, verdicts):
    """판정과 정확히 맞는 선지 목록 (agent.choose와 같은 규칙)."""
    ok = [n for n, req in parsed["choices"].items() if all(verdicts[lab] == want for lab, want in req.items())]
    return ok if parsed["kind"] != "single" or len(ok) == 1 else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", required=True, help="검증할 결과 파일 이름 (outputs/<이름>.jsonl)")
    p.add_argument("--src-th", type=float, default=0.6, help="원문 문장 문서를 검증 자료로 쓸 최소 포함도")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--dry-run", action="store_true", help="호출 없이 대상 지문 수만 센다")
    args = p.parse_args()
    args.src = check_from(args.src)
    if not args.dry_run:
        from llm import require_key
        require_key()

    by_id = {d["id"]: d for d in load_corpus()}
    src = {r["id"]: r["items"] for r in load_jsonl(item_sources_path())} if item_sources_path().exists() else {}
    run = load_jsonl(ROOT / "outputs" / f"{args.src}.jsonl")

    jobs, info, kinds = [], {}, {}
    for r in run:
        parsed = parse(r["question"])
        if not parsed:
            continue
        bl = blocks(r["response"])
        docs = [by_id[i] for i in r["contexts"] if i in by_id]
        verdicts = {}
        for lab, text in parsed["items"].items():
            kind, v = check_item(bl[lab], docs)[:2] if lab in bl else ("블록 없음", None)
            kinds[kind] = kinds.get(kind, 0) + 1
            verdicts[lab] = v
            if kind in WEAK and v is not None:
                ev = evidence(r, lab, bl[lab], src.get(r["id"], {}).get(lab), by_id, args.src_th)
                if ev:
                    jobs.append({"id": r["id"], "label": lab, "kind": kind, "orig": v, "docs": ev,
                                 "prompt": prompt(parsed["stem"], lab, text, ev)})
        info[r["id"]] = (parsed, verdicts)
    n_weak = sum(kinds.get(k, 0) for k in WEAK)
    print(f"지문 {sum(kinds.values())}개 근거 유형: {kinds}")
    print(f"검증 대상(근거가 약한 지문) {n_weak}개 중 근거 자료가 있어 검증할 지문 {len(jobs)}개 "
          f"({len({j['id'] for j in jobs})}문항)")
    if args.dry_run:
        return

    checks = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(check, j) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="factcheck"):
            job, v, out, usage = fut.result()
            checks[(job["id"], job["label"])] = (job, v, out, usage, quote_ok(out, job["docs"]))

    results, stat = [], {"같음": 0, "반대": 0, "확인 불가": 0, "뒤집음": 0, "답 바뀜": 0}
    for r in run:
        mine = [(k, c) for k, c in checks.items() if k[0] == r["id"]]
        fc, flips = [], {}
        for (_, lab), (job, v, out, usage, qok) in mine:
            res = "확인 불가" if v is None else ("같음" if v == job["orig"] else "반대")
            stat[res] += 1
            flip = res == "반대" and qok
            if flip:
                flips[lab] = v
                stat["뒤집음"] += 1
            fc.append({"label": lab, "kind": job["kind"], "orig": job["orig"], "checker": v, "quote_ok": qok,
                       "flipped": flip, "docs": [d["id"] for d in job["docs"]], "response": out})
        usage = {"cost": sum(cost_of(c[3]) for _, c in mine)}
        new = dict(r, factcheck=fc, factcheck_usage=usage, pre_fc_pred=r["pred"])
        if flips and r["id"] in info:
            parsed, verdicts = info[r["id"]]
            if all(v is not None for v in verdicts.values()):
                cands = consistent(parsed, {**verdicts, **flips})
                if len(cands) == 1 and cands[0] != r["pred"]:
                    new["pred"], new["correct"] = cands[0], cands[0] == r["answer"]
                    stat["답 바뀜"] += 1
        results.append(new)

    out = ROOT / "outputs" / f"{args.src}_fc.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from diagnose import gold_truth  # 보고용: 뒤집은 판정이 실제로 맞았는지 (선택에는 쓰지 않음)
    flip_ok = flip_n = 0
    for r in results:
        parsed = info.get(r["id"], (None,))[0]
        for f_ in r["factcheck"]:
            if f_["flipped"] and parsed and r["answer"] in parsed["choices"]:
                flip_n += 1
                flip_ok += gold_truth(parsed, r["answer"])[f_["label"]] == f_["checker"]
    n_ok = sum(r["correct"] for r in results)
    fix = sum(r["correct"] and r["pre_fc_pred"] != r["answer"] for r in results)
    broke = sum(not r["correct"] and r["pre_fc_pred"] == r["answer"] for r in results)
    dev = [r for r in results if r["id"].startswith(("2024", "2025"))]
    test = [r for r in results if r["id"].startswith("2026")]
    print(f"\n검증자 판정: 원래와 같음 {stat['같음']} / 반대 {stat['반대']} / 확인 불가 {stat['확인 불가']}")
    print(f"판정을 뒤집은 지문 {stat['뒤집음']}개 (반대 + 인용이 자료에 그대로 있음) → 그중 실제로 맞게 고친 지문 {flip_ok}/{flip_n}")
    print(f"답이 바뀐 문항 {stat['답 바뀜']}개: 고친 {fix} / 망친 {broke}")
    print(f"[{args.src}_fc] 정확도 {100 * n_ok / len(results):.2f}% ({n_ok}/{len(results)}) | "
          f"dev {100 * sum(r['correct'] for r in dev) / len(dev):.2f}% | test {100 * sum(r['correct'] for r in test) / len(test):.2f}% | "
          f"검증 비용 ${sum(cost_of(r['factcheck_usage']) for r in results):.3f}  → {out}")


if __name__ == "__main__":
    main()
