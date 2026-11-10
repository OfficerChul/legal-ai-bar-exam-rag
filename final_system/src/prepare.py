"""원본 데이터(data/legal-AI)를 실험용 jsonl로 변환한다.

출력:
  data/processed/exam.jsonl     2024~2026 변시 선택형 450문항
  data/processed/corpus.jsonl   과목별 검색 문서 (판결요지·결정요지·조문)

코퍼스 옵션 (legalAI 레포의 majority_only·majority_only_const·dedupe_const·const_reasons와 같은 처리).
하나라도 주면 corpus.jsonl은 그대로 두고 corpus_<태그>.jsonl을 만든다. 실험은 CORPUS=<태그>로 고른다 (corpus.py)
  --majority-only 공법,형사법,민사법 (또는 헌재, 행정)
        고른 과목의 판례 요지에서 반대·별개·보충의견을 빼고 다수의견만 남긴다 (의견 표시가 있는 전합 판결만 바뀜).
        헌재를 고르면 헌재 결정요지를 법정의견만 남긴다 (주문과 맞는 의견 기준, opinions.court_opinion_text).
        공법 = 행정 + 헌재. 헌재만 켜려면 --majority-only 헌재 (legalAI의 majority_only_const만 켠 설정)
  --dedupe-const
        헌재 결정 중 선고일자와 이유(공백 무시)가 같은 것(병합 사건 등)은 하나만 남긴다. 결정요지가 있는 쪽 우선
  --const-reasons
        헌재 결정 이유의 법정의견 부분(opinions.court_reasons)을 800자 이하 문단으로 잘라 검색 문서로 추가한다
        (id cc-<행>-r<번호>, source 헌재/이유). 결정요지가 있는 결정만
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from corpus import corpus_path
from opinions import court_opinion_text, court_reasons, majority_text

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "legal-AI"
STATUTES = ROOT / "data" / "statutes"
OUT = ROOT / "data" / "processed"

YEARS = [2024, 2025, 2026]

# 과목 → 검색 대상. 변시 민사법 선택형에는 상법 문항도 포함되므로 상법을 민사법에 넣는다.
STATUTE_SUBJECT = {
    "헌법": "공법", "헌법재판소법": "공법", "행정기본법": "공법",
    "형법": "형사법", "형사소송법": "형사법",
    "민법": "민사법", "민사소송법": "민사법", "상법": "민사법",
}
GENERAL_SHEET_SUBJECT = {"행정": "공법", "형사": "형사법", "민사": "민사법", "가사": "민사법"}


def clean(x):
    return "" if pd.isna(x) else str(x).strip()


def build_exam():
    df = pd.read_excel(RAW / "bar_exam.xlsx")
    rows = []
    for year in YEARS:
        for _, r in df.iterrows():
            rows.append({
                "id": f"{year}-{r['S']}-{int(r['Q']):02d}",
                "year": year,
                "subject": r["S"],
                "q": int(r["Q"]),
                "question": clean(r[f"{year}q"]),
                "answer": int(r[f"{year}a"]),
            })
    return rows


# --majority-only 단위: 행정(대법원 행정 판결), 헌재(헌재 결정), 형사법, 민사법(민사·가사). 공법은 행정 + 헌재
MAJORITY_ALIAS = {"공법": {"행정", "헌재"}, "행정": {"행정"}, "헌재": {"헌재"},
                  "형사": {"형사법"}, "형사법": {"형사법"}, "민사": {"민사법"}, "민사법": {"민사법"}}
SHEET_UNIT = {"행정": "행정", "형사": "형사법", "민사": "민사법", "가사": "민사법"}
REASON_CHARS = 800  # 이유 문단 최대 글자 수 (arctic-ko 512토큰 안, legalAI max_chars와 같음)


def join_reasons(df):
    """이유(0), 이유(1), ...은 엑셀 셀 글자 수 제한으로 나눈 것이라 그대로 이어 붙인다."""
    cols = sorted((c for c in df.columns if re.fullmatch(r"이유\(\d+\)", str(c))), key=lambda c: int(str(c)[3:-1]))
    return df[cols].fillna("").astype(str).agg("".join, axis=1) if cols else pd.Series("", index=df.index)


def dedupe_const(rows):
    """선고일자와 이유(공백 무시)가 같은 헌재 결정은 하나만 남긴다. 결정요지가 있는 쪽이 이기고,
    이유가 비어 있는 결정은 비교할 게 없어 모두 남긴다. rows: [(행 번호, 행)]"""
    kept, out = {}, []  # kept: 키 → out 안의 위치
    for i, r in rows:
        reasons = r["이유"]
        if not reasons:
            out.append((i, r))
            continue
        key = (clean(r["선고일자"]), re.sub(r"\s+", "", reasons))
        pos = kept.get(key)
        if pos is None:
            kept[key] = len(out)
            out.append((i, r))
        elif clean(r["결정요지"]) and not clean(out[pos][1]["결정요지"]):
            out[pos] = (i, r)
    return out


_PARAGRAPH = re.compile(r"\n+|(?=\[\d+\])")
# 한글 어미 + 마침표에서만 문장을 끊어 날짜("2010. 1. 1.")와 목록 표시("다. 사실의")는 자르지 않는다
_SENTENCE = re.compile(r"(?<=[가-힣][다음함임됨]\.)\s+")


def chunk_text(text, max_chars=REASON_CHARS):
    """문단, 그다음 문장 단위로 max_chars자 이하 덩어리에 채워 넣는다 (legalAI index.chunk_text)."""
    pieces = []
    for para in _PARAGRAPH.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        for sent in _SENTENCE.split(para):
            sent = sent.strip()
            pieces += [sent[i:i + max_chars] for i in range(0, len(sent), max_chars) if sent]  # 너무 긴 문장은 강제로 자름
    chunks, buf = [], ""
    for piece in pieces:
        if buf and len(buf) + 1 + len(piece) > max_chars:
            chunks.append(buf)
            buf = piece
        else:
            buf = f"{buf}\n{piece}" if buf else piece
    if buf:
        chunks.append(buf)
    return chunks


def build_court_docs(majority=(), dedupe=False, const_reasons=False):
    """majority: 다수의견·법정의견만 남길 단위(행정, 헌재, 형사법, 민사법). dedupe·const_reasons는 헌재 결정에만 적용된다."""
    docs = []
    stats = {"다수의견 필터로 바뀐 판결": 0, "법정의견 필터로 바뀐 결정": 0, "중복으로 뺀 헌재 결정": 0, "이유 문단": 0}
    general = pd.read_excel(RAW / "general_court.xlsx", sheet_name=None)
    for sheet, df in general.items():
        subject = GENERAL_SHEET_SUBJECT[sheet]
        for i, r in df.iterrows():
            summary = clean(r["판결요지"])
            if not summary:  # 판결요지 없는 판결은 중요도가 낮다는 안내에 따라 제외
                continue
            if SHEET_UNIT[sheet] in majority:
                filtered = majority_text(summary)
                stats["다수의견 필터로 바뀐 판결"] += filtered != summary
                summary = filtered
            docs.append({
                "id": f"gc-{sheet}-{i}",
                "subject": subject,
                "source": f"판례/{sheet}",
                "title": clean(r["판결번호"]),
                "issue": clean(r["판시사항"]),
                "text": summary,
                "refs": clean(r["참조조문"]),
            })
    df = pd.read_excel(RAW / "const_court.xlsx")
    df["이유"] = join_reasons(df).str.strip()
    rows = list(df.iterrows())
    if dedupe:
        n = len(rows)
        rows = dedupe_const(rows)
        stats["중복으로 뺀 헌재 결정"] = n - len(rows)
    for i, r in rows:
        summary = clean(r["결정요지"])
        if not summary:
            continue
        if "헌재" in majority:
            filtered = court_opinion_text(summary, clean(r["주문"]))
            stats["법정의견 필터로 바뀐 결정"] += filtered != summary
            summary = filtered
        doc = {
            "id": f"cc-{i}",
            "subject": "공법",
            "source": "헌재",
            "title": clean(r["판결번호"]),
            "issue": clean(r["판시사항"]),
            "text": summary,
            "refs": clean(r["참조조문"]),
        }
        docs.append(doc)
        if const_reasons:
            for j, part in enumerate(chunk_text(court_reasons(r["이유"], clean(r["주문"])))):
                docs.append({**doc, "id": f"cc-{i}-r{j}", "source": "헌재/이유", "text": part})
                stats["이유 문단"] += 1
    return docs, stats


def corpus_tag(majority, dedupe, const_reasons):
    """옵션을 코퍼스 태그로. 예: maj-pub+civ_dedup_creason, maj-const. 옵션이 없으면 빈 문자열(기본 corpus.jsonl)."""
    parts = []
    if majority:
        public = ["pub"] if {"행정", "헌재"} <= majority else ["adm"] * ("행정" in majority) + ["const"] * ("헌재" in majority)
        codes = public + ["crim"] * ("형사법" in majority) + ["civ"] * ("민사법" in majority)
        parts.append("maj-" + "+".join(codes))
    if dedupe:
        parts.append("dedup")
    if const_reasons:
        parts.append("creason")
    return "_".join(parts)


ARTICLE = re.compile(r"^\*\*(제\d+조(?:의\d+)?)(?:\((.*?)\))?\*\*\s*$")


def build_statute_docs():
    """조문 단위로 자른다. 상위 편·장·절 제목을 함께 붙여 검색 문맥을 준다."""
    docs = []
    for path in sorted(STATUTES.glob("*.md")):
        # zip이 맥에서 만들어져 리눅스(Colab)에선 파일명이 자모 분리형(NFD)으로 풀린다
        law = unicodedata.normalize("NFC", path.stem)
        headings, cur, body = {}, None, []

        def flush():
            if cur and body:
                art, title, ctx = cur
                docs.append({
                    "id": f"st-{law}-{art}",
                    "subject": STATUTE_SUBJECT[law],
                    "source": f"법률/{law}",
                    "title": f"{law} {art}" + (f"({title})" if title else ""),
                    "issue": ctx,
                    "text": "\n".join(body).strip(),
                    "refs": "",
                })

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                level = len(line) - len(line.lstrip("#"))
                headings = {k: v for k, v in headings.items() if k < level}
                headings[level] = line.lstrip("#").strip()
                continue
            m = ARTICLE.match(line.strip())
            if m:
                flush()
                ctx = " > ".join(headings[k] for k in sorted(headings) if k > 1)
                cur, body = (m.group(1), m.group(2), ctx), []
            elif cur and line.strip():
                body.append(line.strip())
        flush()
    return docs


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_subjects(value):
    out = set()
    for s in filter(None, (x.strip() for x in (value or "").split(","))):
        if s not in MAJORITY_ALIAS:
            raise SystemExit(f"--majority-only: 알 수 없는 과목 {s!r} (공법, 헌재, 행정, 형사법, 민사법 중 쉼표로)")
        out |= MAJORITY_ALIAS[s]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--majority-only", default="", help="다수의견(헌재는 법정의견)만 남길 과목: 공법(=행정+헌재), 헌재, 행정, 형사법, 민사법 중 쉼표로")
    p.add_argument("--dedupe-const", action="store_true", help="선고일자·이유가 같은 헌재 결정은 하나만")
    p.add_argument("--const-reasons", action="store_true", help="헌재 이유의 법정의견 부분을 문단 단위 검색 문서로 추가")
    args = p.parse_args()
    majority = parse_subjects(args.majority_only)
    tag = corpus_tag(majority, args.dedupe_const, args.const_reasons)

    OUT.mkdir(parents=True, exist_ok=True)
    exam = build_exam()
    write_jsonl(OUT / "exam.jsonl", exam)
    print(f"exam: {len(exam)}문항")

    statutes = build_statute_docs()
    courts, stats = build_court_docs(majority, args.dedupe_const, args.const_reasons)
    corpus = statutes + courts
    path = corpus_path(tag)
    write_jsonl(path, corpus)
    counts = pd.DataFrame(corpus).groupby(["subject", "source"]).size()
    print(f"corpus: {len(corpus)}건 (조문 {len(statutes)}, 판례/결정 {len(courts)}) → {path.name}")
    print(counts.to_string())
    if tag:
        print("  " + ", ".join(f"{k} {v}" for k, v in stats.items() if v))
        print(f"이 코퍼스로 실험하려면: CORPUS={tag} python src/run.py ...")
