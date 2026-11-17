"""실행 결과(outputs/*.jsonl) 중 보고서에 쓰는 것만 골라 results/ 에 .jsonl.gz로 압축해 넣는다.

  python tools/pack_results.py <outputs 폴더>                 # 아래 목록 전체
  python tools/pack_results.py outputs <실행 이름> [...]       # 새 실험만 results/ablation에 추가
  python tools/pack_results.py outputs --group rerun <실행 이름> [...]   # results/<group>에 추가 (rerun, vote 등)

없는 파일은 건너뛰고 목록만 알려 준다. 같은 이름이 이미 있으면 덮어쓴다.
"""
import gzip
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S1 = "bm25+arctic-ko_k10-ko4_opt_exp_sel12_aln"

FINAL = [
    "b0",                       # 검색 없음 (기준선)
    S1,                         # 1단계
    f"{S1}_refs_sf70_rt",       # 2단계
    f"{S1}_refs_sf70_rt_fc",    # 3단계
    f"{S1}_refs_sf70_rt_fc_vote4",  # 4단계 = 최종
]

ABLATION = [
    # 검색기 (문제 전체로 검색, 문서 5개)
    "bm25_k5", "arctic-ko_k5", "kure_k5", "bge-m3_k5",
    "bm25+arctic-ko_k5", "bm25+kure_k5", "bm25+arctic-ko+kure_k5",
    # 문서 수
    "bm25+arctic-ko_k3", "bm25+arctic-ko_k10",
    # 질의 구성 (조합형 버그 수정 전)
    "bm25+arctic-ko_k5_cite", "bm25+arctic-ko_k5_opt", "bm25+arctic-ko_k5_exp", "bm25+arctic-ko_k5_opt_exp",
    "bm25+arctic-ko_k5_opt_cite", "bm25+arctic-ko_k5_opt_exp_cite", "bm25+arctic-ko_k10_opt_exp",
    "bm25+arctic-ko_rr-bge-v2-m3_k5_opt_exp",   # 일반 리랭커
    "bm25+arctic-ko_k5_opt_exp_item",           # 지문별로 따로 풀기
    # 버그 수정 후
    "bm25+arctic-ko_k5_opt_exp_fix",            # 조합형 버그 수정
    "bm25+arctic-ko_k5_opt_exp_aln",            # 근거 정렬 프롬프트
    "bm25+arctic-ko_k5_opt_exp_ecite_aln",      # 확장문 조문 첨부
    "bm25+arctic-ko_k5_opt_exp_st1_aln",        # 조문 따로 검색
    f"{S1}_src70",                              # 원문 대조표를 전 문항에
    f"{S1}_refs_sf70",                          # 참조조문 + 원문 1순위를 전 문항에
    # 법률 특화 리랭커 EVE (지문별 쿼리만, 2,048토큰)
    "bm25+arctic-ko_irr-eve30_k10-ko4_opt_exp_sel12_aln",
    "bm25+arctic-ko_irr-eve30_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt",
    "bm25+arctic-ko_irr-eve30_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc",
    # MongoDB(Voyage AI) 리랭커 (지문별 쿼리만, API)
    "bm25+arctic-ko_irr-rerank3lite-30_k10-ko4_opt_exp_sel12_aln",
    "bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln",
    "bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt",
    "bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc",
    "bm25+arctic-ko_irr-rerank3-30_k10-ko4_opt_exp_sel12_aln_refs_sf70_rt_fc_vote4",
    # 판결 이유 문단 보강
    f"{S1}_refs_sf70_rt_fc_vote4_rb70_all", f"{S1}_refs_sf70_rt_fc_vote4_rb70q_all",
    # 조합형 버그 수정 후 다시 돌린 리랭커·지문별 판정 (기준 bm25+arctic-ko_k5_opt_exp_fix)
    "bm25+arctic-ko_rr-bge-v2-m3_k5_opt_exp_fix", "bm25+arctic-ko_k5_opt_exp_item_fix",
    # 1단계에서 지문 검색어당 문서 수 (지금 4개)
    *[f"bm25+arctic-ko_k10-ko{k}_opt_exp_sel12_aln" for k in (3, 5, 7, 9, 12)],
    # 1단계에서 하나씩 빼기
    "bm25+arctic-ko_k10-ko4_opt_sel12_aln",     # 쿼리 확장 없음
    "bm25+arctic-ko_k10_exp_sel12_aln",         # 지문별 검색 없음
    "bm25_k10-ko4_opt_exp_sel12_aln",           # arctic-ko 없음 (BM25만)
    "bm25+arctic-ko_k10-ko4_opt_exp_aln",       # 자료 고르기 없음 (후보 전부 첨부)
    "bm25+arctic-ko_k10-ko4_opt_exp_sel12",     # 근거 정렬 프롬프트 없음
    # 1단계에서 자료 고르기 상한 (지금 12개)
    f"{S1}".replace("sel12", "sel3"), f"{S1}".replace("sel12", "sel6"),
]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    args = sys.argv[2:]
    group = "ablation"
    if args[:1] == ["--group"]:
        group, args = args[1], args[2:]
    extra = [n.removesuffix(".jsonl") for n in args]
    groups = ((group, extra),) if extra else (("final", FINAL), ("ablation", ABLATION))
    packed, missing = 0, []
    for group, names in groups:
        out_dir = ROOT / "results" / group
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            f = src / f"{name}.jsonl"
            if not f.exists():
                missing.append(f"{group}/{name}")
                continue
            # mtime=0: 같은 파일이면 압축 결과도 같게 (git에 불필요한 변경이 안 생기도록)
            with open(f, "rb") as fi, open(out_dir / f"{name}.jsonl.gz", "wb") as raw, \
                    gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fo:
                shutil.copyfileobj(fi, fo)
            packed += 1
    print(f"압축해 넣은 결과 {packed}개 → {ROOT / 'results'}")
    if missing:
        print(f"없어서 건너뛴 결과 {len(missing)}개:")
        for m in missing:
            print("  -", m)


if __name__ == "__main__":
    main()
