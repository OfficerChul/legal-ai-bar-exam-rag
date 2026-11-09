"""원본 데이터(data/legal-AI)를 실험용 jsonl로 변환한다.

출력:
  data/processed/exam.jsonl     2024~2026 변시 선택형 450문항
  data/processed/corpus.jsonl   과목별 검색 문서 (판결요지·결정요지·조문)
"""
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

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


def build_court_docs():
    docs = []
    general = pd.read_excel(RAW / "general_court.xlsx", sheet_name=None)
    for sheet, df in general.items():
        for i, r in df.iterrows():
            summary = clean(r["판결요지"])
            if not summary:  # 판결요지 없는 판결은 중요도가 낮다는 안내에 따라 제외
                continue
            docs.append({
                "id": f"gc-{sheet}-{i}",
                "subject": GENERAL_SHEET_SUBJECT[sheet],
                "source": f"판례/{sheet}",
                "title": clean(r["판결번호"]),
                "issue": clean(r["판시사항"]),
                "text": summary,
                "refs": clean(r["참조조문"]),
            })
    df = pd.read_excel(RAW / "const_court.xlsx")
    for i, r in df.iterrows():
        summary = clean(r["결정요지"])
        if not summary:
            continue
        docs.append({
            "id": f"cc-{i}",
            "subject": "공법",
            "source": "헌재",
            "title": clean(r["판결번호"]),
            "issue": clean(r["판시사항"]),
            "text": summary,
            "refs": clean(r["참조조문"]),
        })
    return docs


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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    exam = build_exam()
    write_jsonl(OUT / "exam.jsonl", exam)
    print(f"exam: {len(exam)}문항")

    statutes = build_statute_docs()
    courts = build_court_docs()
    corpus = statutes + courts
    write_jsonl(OUT / "corpus.jsonl", corpus)
    counts = pd.DataFrame(corpus).groupby(["subject", "source"]).size()
    print(f"corpus: {len(corpus)}건 (조문 {len(statutes)}, 판례/결정 {len(courts)})")
    print(counts.to_string())
