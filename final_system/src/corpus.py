"""코퍼스 변형 고르기.

prepare.py에 옵션(--majority-only, --dedupe-const, --const-reasons)을 주면 기본 corpus.jsonl 대신
data/processed/corpus_<태그>.jsonl을 만든다. 실험 스크립트는 환경변수 CORPUS=<태그>로 그 코퍼스를 쓴다.

  python src/prepare.py --majority-only 공법,민사법 --dedupe-const   → corpus_maj-pub+civ_dedup.jsonl
  CORPUS=maj-pub+civ_dedup python src/run.py ...                    → outputs/c-maj-pub+civ_dedup_<이름>.jsonl

CORPUS를 비우면 지금까지와 똑같이 corpus.jsonl을 쓰고, 캐시·결과 파일 이름도 바뀌지 않는다.
변형 코퍼스는 문서 id가 기본 코퍼스와 같아도 본문이 다르므로, BM25 토큰·문서 임베딩·원문 문장(item_sources)
캐시를 따로 두고, run.py 결과 이름 앞에 c-<태그>_를 붙여 기본 코퍼스 결과와 섞이지 않게 한다.
(앞에 붙이므로 2~4단계 이름 _refs_sf70_rt, _fc, _vote4는 지금처럼 1단계 이름 뒤에 이어진다)
"""
import hashlib
import json
import os
from pathlib import Path

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"
TAG = os.environ.get("CORPUS", "").strip()


def corpus_path(tag=None):
    tag = TAG if tag is None else tag
    return PROC / (f"corpus_{tag}.jsonl" if tag else "corpus.jsonl")


def load_corpus():
    path = corpus_path()
    if not path.exists():
        hint = f"python src/prepare.py <옵션>으로 태그 {TAG!r}의 코퍼스를 먼저 만들 것" if TAG else "python src/prepare.py"
        raise SystemExit(f"{path}가 없습니다 → {hint}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def cache_suffix(corpus):
    """캐시 파일 이름에 붙일 꼬리표. 기본 코퍼스는 빈 문자열(기존 캐시 그대로),
    변형 코퍼스는 태그 + 본문 해시라서 opinions.py를 고쳐 본문이 바뀌면 캐시도 새로 만든다."""
    if not TAG:
        return ""
    h = hashlib.sha1()
    for d in corpus:
        h.update("\x1f".join((d["id"], d["title"], d["issue"], d["text"])).encode("utf-8"))
        h.update(b"\x1e")
    return f"_{TAG}_{h.hexdigest()[:8]}"


def name_prefix():
    """run.py 결과 이름 앞에 붙일 꼬리표."""
    return f"c-{TAG}_" if TAG else ""


def check_from(name):
    """--from·--route-from 등으로 읽는 이전 결과가 지금 CORPUS와 같은 코퍼스로 만든 것인지 확인하고, 실제 결과 이름을 돌려준다.
    CORPUS=<태그>일 때 c-로 시작하지 않는 이름(README의 S1 그대로 등)은 c-<태그>_를 붙여 같은 코퍼스 결과를 읽는다.
    문서 id는 코퍼스끼리 겹치므로, 섞이면 오류 없이 다른 본문을 붙이게 된다."""
    if not name:
        return name
    if TAG and not name.startswith("c-"):
        name = name_prefix() + name
    if TAG and not name.startswith(name_prefix()):
        raise SystemExit(f"{name}: CORPUS={TAG}인데 이 결과는 c-{TAG}_로 시작하지 않습니다 (다른 코퍼스 결과)")
    if not TAG and name.startswith("c-"):
        raise SystemExit(f"{name}: 변형 코퍼스 결과입니다. 같은 CORPUS=<태그>를 지정해서 실행할 것")
    return name


def item_sources_path():
    """sources.py가 만드는 지문별 원문 문장. 변형 코퍼스는 본문이 달라 따로 만든다."""
    return PROC / (f"item_sources_{TAG}.jsonl" if TAG else "item_sources.jsonl")
