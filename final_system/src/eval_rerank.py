"""리랭커 무료 점검 (LLM 호출 없음, GPU 권장).

지문과 거의 같은 원문 문장(sources.py, 포함도 --th 이상)이 있는 지문마다, 지금 검색(BM25+arctic-ko RRF)으로 후보 --cand개를 만들고
그 원문 문서가 몇 위에 오는지 센다. 리랭커가 원문 문서를 지문별 자료 상위 4개(--k-option 4) 안으로 더 많이 올리는지 본다.
'이웃 판례'(같은 용어, 다른 법률·사안)에 밀려 맞는 판례가 빠지던 오류를 직접 겨냥한 지표다.

  python src/eval_rerank.py --rerankers qwen3-0.6b,ysmeta/EVE-Rerank-1.0-Legal,qwen3-4b --limit 150 --cand 30 --max-len 512
  python src/eval_rerank.py --rerankers qwen3-4b --limit 150 --cand 30 --max-len 512   # 같은 표본이면 이전 결과와 함께 표시
  python src/eval_rerank.py --rerankers qwen3-0.6b,ysmeta/EVE-Rerank-1.0-Legal --limit 150 --cand 30 --max-len 2048 --batch 4
  (512토큰이면 원문 문장의 약 절반이 잘린다: 원문 문장이 문서 앞에서 중앙값 349자, 400자 뒤가 46%)
  (T4 기준 EVE 지문당 약 1초, Qwen3 0.6B 약 2초, 4B 약 15초. 리랭커마다 끝나는 즉시 표를 출력·저장한다)
  --rerankers: rerank.py 이름(bge-v2-m3, bge-v2-m3-ko, qwen3-0.6b, qwen3-4b) 또는 Hugging Face cross-encoder id('/' 포함)
  --limit: '원문 문서가 1차 자료에 없던 지문'을 먼저 모두 넣고 나머지를 무작위로 채운다

주의: 원문 문장은 BM25 상위 100건에서 찾은 것이라 RRF에 약간 유리한 지표다 (리랭커 간 비교는 같은 후보라 공정).
"""
import argparse
import json
import random
from pathlib import Path

from tqdm import tqdm

from corpus import item_sources_path, load_corpus
from dense import doc_text
from pipeline import Pipeline, rrf
from rerank import CROSS_ENCODERS, LEGAL_INSTRUCT, QWEN3, Qwen3Reranker, VoyageReranker, is_voyage
from retrieve import option_items

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


class CrossEncoder:
    """rerank.py의 bge 계열 이름 또는 Hugging Face cross-encoder id (예: ysmeta/EVE-Rerank-1.0-Legal)."""
    def __init__(self, name, max_len, batch_size):
        import torch
        from sentence_transformers import CrossEncoder as CE
        self.model = CE(CROSS_ENCODERS.get(name, name), max_length=max_len)
        if torch.cuda.is_available():
            self.model.model.half()
        self.batch_size = batch_size

    def scores(self, query, docs):
        return self.model.predict([(query, doc_text(d)) for d in docs], batch_size=self.batch_size).tolist()


class Qwen3LastToken(Qwen3Reranker):
    """rerank.Qwen3Reranker와 같은 점수. T4 코랩에서 4B가 돌도록 두 가지만 바꿨다.
    - 가중치를 RAM을 거치지 않고 GPU에 바로 올린다 (RAM 12.7GB에서 4B 로딩이 멈췄음)
    - 어휘 전체 점수(lm_head)를 마지막 위치에서만 계산한다 (모든 위치에서 계산하면 GPU 메모리 부족)"""
    def __init__(self, name, max_len=1024, batch_size=8, dtype="fp16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        hf = QWEN3[name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(hf, padding_side="left")
        dtype = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
        if self.device == "cpu":
            dtype = torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(hf, dtype=dtype, device_map=self.device).eval()
        except Exception as e:  # 구버전 transformers·accelerate 없음 → 기존 방식
            print(f"[{name}] GPU 직접 로딩 실패({type(e).__name__}), 기존 방식으로 로딩", flush=True)
            self.model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=dtype).to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_len, self.batch_size = max_len, batch_size

    def scores(self, query, docs):
        pairs = [f"<Instruct>: {LEGAL_INSTRUCT}\n<Query>: {query}\n<Document>: {doc_text(d)}" for d in docs]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                h = self.model.model(**self._inputs(pairs[i:i + self.batch_size]), use_cache=False).last_hidden_state
                logits = self.model.lm_head(h[:, -1, :])  # 왼쪽 패딩이라 마지막 위치가 실제 마지막 토큰
                yn = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                out += self.torch.log_softmax(yn, dim=1)[:, 1].exp().tolist()
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rerankers", default="qwen3-0.6b",
                   help="쉼표 구분: bge-v2-m3, bge-v2-m3-ko, qwen3-0.6b, qwen3-4b, Hugging Face cross-encoder id "
                        "또는 MongoDB API rerank-3, rerank-3-lite (끝에 -noinst를 붙이면 검색 지시문 없이)")
    p.add_argument("--cand", type=int, default=50, help="지문별 리랭크 후보 수 (run.py --cand와 같게)")
    p.add_argument("--th", type=float, default=0.7, help="원문 문장으로 인정할 최소 포함도")
    p.add_argument("--limit", type=int, default=0,
                   help="지문 표본 수 (0=전부). '1차 자료에 없던 지문'을 먼저 모두 넣고 나머지는 무작위로 채운다")
    p.add_argument("--max-len", type=int, default=512, help="리랭커 입력 최대 토큰 (길수록 느림)")
    p.add_argument("--batch", type=int, default=8, help="리랭커 배치 크기")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "fp32", "bf16"],
                   help="Qwen3 리랭커 정밀도. Qwen3는 bf16으로 학습돼 fp16에서 값이 넘칠 수 있다 (T4는 bf16 미지원, fp32는 느리고 4B는 메모리 초과)")
    p.add_argument("--base", default="bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln",
                   help="'원문 문서가 1차 자료에 없던 지문'을 가를 1차 결과 파일")
    p.add_argument("--fresh", action="store_true",
                   help="이전 점검 결과(outputs/rerank_eval.json)를 불러오지 않는다. 기본은 같은 표본이면 이전 결과를 표에 함께 보여 준다")
    args = p.parse_args()

    exam = {it["id"]: it for it in load_jsonl(PROC / "exam.jsonl")}
    src = {r["id"]: r["items"] for r in load_jsonl(item_sources_path())}
    base_path = ROOT / "outputs" / f"{args.base}.jsonl"
    if base_path.exists():
        base = {r["id"]: r for r in load_jsonl(base_path)}
    else:  # 레포에 저장된 결과(results/final/*.jsonl.gz)
        import gzip
        with gzip.open(ROOT / "results" / "final" / f"{args.base}.jsonl.gz", "rt", encoding="utf-8") as f:
            base = {r["id"]: r for r in map(json.loads, f)}
    targets = []  # (문항, 라벨, 지문, 원문 문서 id, 1차 자료에 원문 문서가 없었는지)
    for qid, items in src.items():
        texts = dict(option_items(exam[qid]["question"]))
        for lab, s in items.items():
            if s["sim"] >= args.th and s["doc"] and lab in texts:
                targets.append((qid, lab, texts[lab], s["doc"], s["doc"] not in base[qid]["contexts"]))
    if args.limit and args.limit < len(targets):
        random.seed(0)
        miss_t = [t for t in targets if t[4]]
        rest = [t for t in targets if not t[4]]
        targets = (random.sample(miss_t, args.limit) if len(miss_t) >= args.limit
                   else miss_t + random.sample(rest, args.limit - len(miss_t)))
    print(f"점검 지문 {len(targets)}개 (그중 원문 문서가 1차 자료에 없던 지문 {sum(t[4] for t in targets)}개)")

    pipe = Pipeline(load_corpus(), ["bm25", "arctic-ko"], None, args.cand, 10, True, 4)
    for r in pipe.retrievers:
        if hasattr(r, "prefetch"):
            r.prefetch([t[2] for t in targets])
    cands = []
    for qid, lab, text, doc, _ in tqdm(targets, desc="retrieve"):
        lists = pipe._search_all([text], exam[qid]["subject"])[0]
        cands.append(lists[0] if len(lists) == 1 else rrf(list(lists), args.cand))
    del pipe, r  # 검색 모델(BM25·arctic-ko)을 내려 리랭커가 쓸 RAM·GPU 메모리를 비운다 (r: 위 반복문의 마지막 검색기)
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

    def rank(docs, did):
        ids = [d["id"] for d in docs]
        return ids.index(did) if did in ids else None

    miss = [t[4] for t in targets]

    def rate(rs, k, only_miss=False):
        sel = [r for r, m in zip(rs, miss) if m or not only_miss]
        return f"{100 * sum(r is not None and r < k for r in sel) / max(1, len(sel)):.1f}%"

    out_path = ROOT / "outputs" / "rerank_eval.json"
    out_path.parent.mkdir(exist_ok=True)

    def report(ranks):
        print(f"\n원문 문서가 지문별 자료 상위 k위 안에 든 비율 (후보 {args.cand}개 안에 든 비율이 리랭커의 상한, "
              f"최대 {args.max_len}토큰)" + (" — 표본은 '1차 자료에 없던 지문' 위주라 전체보다 어려움" if args.limit else ""))
        print(f"{'방식':<30} {'상위 4':>8} {'상위 10':>8} {'후보 안':>8} | {'1차 자료에 없던 지문: 상위 4':>8}")
        for name, rs in ranks.items():
            print(f"{name:<30} {rate(rs, 4):>8} {rate(rs, 10):>8} {rate(rs, args.cand):>8} | {rate(rs, 4, True):>8}")
        json.dump({"targets": [list(t[:2]) + [t[3], t[4]] for t in targets], "ranks": ranks},
                  open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"→ {out_path}\n", flush=True)

    ranks = {"RRF (지금)": [rank(c, t[3]) for c, t in zip(cands, targets)]}
    names = args.rerankers.split(",")
    # 표에 쓰는 이름: 설정까지 붙인다 (이전 512토큰·fp16 결과는 이름만 있음)
    label = {n: n if is_voyage(n) else f"{n} @{args.max_len}" + (f" {args.dtype}" if n in QWEN3 else "") for n in names}
    if out_path.exists() and not args.fresh:  # 같은 표본이면 이전에 잰 리랭커 결과를 표에 함께 싣는다
        old = json.load(open(out_path, encoding="utf-8"))
        if [tuple(x[:2]) for x in old["targets"]] == [tuple(t[:2]) for t in targets]:
            kept = {k: v for k, v in old["ranks"].items() if k not in ranks and k not in label.values()}
            ranks.update(kept)
            if kept:
                print(f"이전 점검 결과 불러옴: {', '.join(kept)}")
    for name in names:
        rr = None
        try:  # 한 리랭커가 실패(메모리 부족, 모델 로드 실패)해도 다음 리랭커는 돈다
            if is_voyage(name):  # API: 후보 전체를 병렬로 먼저 매겨 캐시에 넣고, 아래 반복문은 캐시만 읽는다
                rr = VoyageReranker(name)
                rr.prefetch([(t[2], c) for c, t in zip(cands, targets)])
            else:
                kw = {"dtype": args.dtype} if name in QWEN3 else {}
                rr = (Qwen3LastToken if name in QWEN3 else CrossEncoder)(name, max_len=args.max_len, batch_size=args.batch, **kw)
            out, bad = [], 0
            for c, t in tqdm(list(zip(cands, targets)), desc=label[name]):
                s = rr.scores(t[2], c)
                bad += sum(not (x == x and abs(x) != float("inf")) for x in s)  # NaN·무한대 = 숫자가 넘쳐 깨진 점수
                out.append(rank([d for _, d in sorted(zip(s, c), key=lambda x: -x[0])], t[3]))
            ranks[label[name]] = out
            print(f"[{label[name]}] 깨진 점수(NaN·무한대) {bad}개 / {sum(len(c) for c in cands)}개")
            report(ranks)  # 다음 리랭커가 실패해도 여기까지의 결과는 남는다
        except Exception as e:
            print(f"[{name}] 실패: {type(e).__name__}: {str(e)[:300]}", flush=True)
        del rr
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
