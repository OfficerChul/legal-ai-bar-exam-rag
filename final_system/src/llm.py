"""Qwen 3.7 Flash (OpenRouter) 호출과 답 파싱."""
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
MODEL = os.getenv("MODEL", "qwen/qwen3.7-flash")
API_KEY = os.getenv("OPENROUTER_API_KEY")
# 키가 없어도 import는 되게 한다 (report·verify·compare처럼 API를 쓰지 않는 도구용). API를 쓰는 스크립트는 시작할 때 require_key()로 확인
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=API_KEY or "missing-key")


def require_key():
    if not API_KEY:
        raise SystemExit("OPENROUTER_API_KEY가 없습니다. Colab은 Secrets(🔑)에, 로컬은 .env에 등록하세요.")

SYSTEM = (
    "당신은 대한민국 변호사시험 선택형 문제를 푸는 법률 전문가입니다. "
    "참고자료가 주어지면 우선 활용하되, 문제와 무관한 자료는 무시하세요. "
    "마지막 줄에 반드시 '정답: N' 형식(N은 1~5)으로 답하세요."
)


def build_prompt(question, contexts=None):
    parts = []
    if contexts:
        parts.append("[참고자료]")
        for i, d in enumerate(contexts, 1):
            parts.append(f"({i}) [{d['source']}] {d['title']}\n{d['text']}")
        parts.append("")
    parts.append("[문제]\n" + question)
    return "\n".join(parts)


# --prompt aligned: 지문마다 '근거 인용 → 대조 → 판정' 순서로 검토시키고, 어느 자료가 어느 지문의 쿼리로 찾아졌는지 알려 준다.
# 오답 진단에서 가장 많았던 '근거 문서를 인용하고도 지문을 틀림(오독·오적용)'을 겨냥한다.
# 지문별 판정 구조(agent.py)와 달리 한 번의 호출에서 문제 전체를 보므로 선지 조합(소거법) 정보는 그대로 쓴다.
SYSTEM_ALIGNED = (
    "당신은 대한민국 변호사시험 선택형 문제를 푸는 법률 전문가입니다. "
    "문제의 각 지문(①~⑤ 또는 ㄱ~ㅁ)을 다음 형식으로 하나씩 검토하세요.\n"
    "[지문 라벨]\n"
    "- 근거: [지문별 관련 자료]와 '문제 전체 관련' 자료 중 이 지문에 직접 해당하는 참고자료 번호와 핵심 문장을 원문 그대로 짧게 인용 "
    "(해당 자료가 없으면 '근거 자료 없음'이라 쓰고 법리에 따라 판단)\n"
    "- 대조: 지문의 서술과 근거 문장의 주체·요건·결론(적극/소극)·원칙과 예외·기간과 숫자·한정어가 같은지 비교\n"
    "- 판정: ○(옳음) 또는 ×(옳지 않음)\n"
    "【판례 결론 아님】 표시가 붙은 반대·소수·별개의견은 판례의 결론이 아닙니다. 참고자료가 지문과 무관하면 억지로 적용하지 마세요. "
    "모든 지문을 판정한 뒤 발문이 묻는 것(옳은 것, 옳지 않은 것, 모두 고른 것, ○× 조합)에 맞는 선지를 고르고, "
    "마지막 줄에 반드시 '정답: N' 형식(N은 1~5)으로 답하세요."
)
DISSENT = re.compile(r"\((?:반대|소수|별개)\s*의견[^)]*\)|재판관[^.\n]{0,80}?(?:반대|별개)\s*의견")
LABEL_ORDER = "①②③④⑤ㄱㄴㄷㄹㅁㅂㅅ"
SHARED_TAGS = ("문제", "쟁점", "명시조문")


# --refs: 판례마다 참조조문(그 판례가 적용한 법률)을 보여 준다. 오답 분석에서 같은 용어로 검색된 '이웃 판례'
# (예: 민법 제621조 임차권등기 판례를 주택임대차보호법 임차권등기명령 지문에 적용)가 틀린 지문의 약 3할이었다.
REFS_RULE = ("판례의 '참조조문'은 그 판례가 적용한 법률입니다. 지문이 다루는 법률·제도와 참조조문이 다르면 "
             "(예: 민법상 임차권등기와 주택임대차보호법상 임차권등기명령) 같은 용어가 나와도 다른 법리이니 근거로 쓰지 마세요. ")
SYSTEM_ALIGNED_REFS = SYSTEM_ALIGNED.replace("참고자료가 지문과 무관하면 억지로 적용하지 마세요. ",
                                             "참고자료가 지문과 무관하면 억지로 적용하지 마세요. " + REFS_RULE)
assert SYSTEM_ALIGNED_REFS != SYSTEM_ALIGNED


def _refs(d, limit=200):
    """참조조문을 한 줄로 ('주택임대차보호법 제3조 제1항\n,\n제3조의3' → '주택임대차보호법 제3조 제1항, 제3조의3')."""
    r = re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", d.get("refs") or "")).strip(" ,")
    return r[:limit] + ("…" if len(r) > limit else "")


def recheck_note(labels):
    return (f"[재검토 안내]\n1차 검토에서 지문 {', '.join(labels)}의 근거를 첨부 원문에서 찾지 못했습니다. "
            "이 지문들은 새로 추가한 자료([지문별 관련 자료]에 표시)까지 포함해 근거 문장을 다시 찾아 판정하세요.\n")


# --rematch-from: 지문과 거의 같은 판례·조문 문장(sources.py)을 찾아 '바뀐 표현'을 보여 준다.
# 변호사시험 오답 지문은 원문의 한두 표현(결론·요건·숫자·주체)만 바꾼 것이 많은데, 모델이 이를 놓치고 ○로 판정하는 오류를 겨냥한다.
def source_note(rows):
    """rows: [(라벨, 자료 번호, 원문 구간, [(원문 표현, 지문 표현)], 반대의견 여부)] (sources.attach_sources)"""
    def change(src, itm):
        if src == "…":
            return itm
        if not src:
            return f"지문에 추가 '{itm}'"
        if not itm:
            return f"원문에서 빠짐 '{src}'"
        return f"원문 '{src}' → 지문 '{itm}'"

    lines = ["[지문별 원문 대조] 각 지문과 가장 비슷한 판례·조문 문장을 코드로 찾은 결과입니다(자동 검색이라 다른 사안일 수 있음). "
             "출제자는 원문 문장의 일부 표현만 바꿔 틀린 지문을 만듭니다."]
    for lab, no, span, changes, dissent in sorted(rows, key=lambda r: LABEL_ORDER.find(r[0])):
        lines.append(f"{lab} — 자료 ({no})의 원문: \"{span}\"" + (" 【반대·별개의견 부분 — 판례 결론 아님】" if dissent else ""))
        lines.append("   바뀐 표현: " + (" / ".join(change(*c) for c in changes) if changes else "없음 (원문 그대로)"))
    lines.append("→ 각 지문의 '대조' 단계에서 위의 바뀐 표현이 주체·요건·결론(적극/소극)·원칙과 예외·기간과 숫자·한정어를 바꾸는지 먼저 확인하세요. "
                 "조사·어순·같은 뜻의 다른 말, 사안에 맞춘 당사자 이름(甲·乙), 이유 부분 생략은 뜻이 바뀐 것이 아닙니다. "
                 "원문이 지문과 다른 쟁점·사안이면 대조에 쓰지 마세요.\n")
    return "\n".join(lines)


def build_prompt_aligned(question, contexts=None, note=None, refs=False):
    parts, by_tag = [], {}
    if contexts:
        parts.append("[참고자료]")
        for i, d in enumerate(contexts, 1):
            tags = d.get("_for") or []
            for t in tags:
                by_tag.setdefault(t, []).append(i)
            text = DISSENT.sub(lambda m: "【판례 결론 아님】" + m.group(0), d["text"])
            ref = f"\n참조조문: {_refs(d)}" if refs and d.get("refs") else ""
            parts.append(f"({i}) [{d['source']}] {d['title']}{ref}\n{text}")
        parts.append("")
        item_tags = sorted((t for t in by_tag if t not in SHARED_TAGS), key=LABEL_ORDER.find)
        if item_tags:
            parts.append("[지문별 관련 자료] (각 지문 내용으로 검색해 찾은 자료)")
            parts += [f"{t}: " + ", ".join(f"({i})" for i in by_tag[t]) for t in item_tags]
            shared = sorted({i for t in SHARED_TAGS for i in by_tag.get(t, [])})
            if shared:
                parts.append("문제 전체 관련: " + ", ".join(f"({i})" for i in shared))
            parts.append("")
    if note:
        parts.append(note)
    parts.append("[문제]\n" + question)
    return "\n".join(parts)


# --select N: 넓게 검색한 후보(약 25개)에서 Qwen이 직접 필요한 자료만 고른다 (LLM 리스트와이즈 리랭킹, RankGPT 계열).
# 조문 보강 실험에서 문서를 더 넣을수록 정확도가 떨어져(83.6 → 80.9%) '덜 넣되 정확하게'를 시험한다. GPU 불필요
SELECT = (
    "아래 [후보 자료]는 변호사시험 문제를 풀기 위해 검색한 판례·조문의 요약입니다. "
    "각 지문(①~⑤ 또는 ㄱ~ㅁ)의 정오를 판단하는 데 직접 필요한 자료만 고르세요. "
    "쟁점이 다른 자료, 단어만 겹치는 자료는 고르지 마세요. 지문마다 근거가 될 자료가 빠지지 않게 하되 최대 {n}개까지입니다. "
    "문제는 풀지 말고, 마지막 줄에 반드시 '선택: 3, 7, 12' 형식으로 자료 번호만 쓰세요."
)
PICKED = re.compile(r"선택\s*[:：]\s*\**\s*([\d,\s]+)")


def _summary(d, limit=350):
    """선택용 요약: 판례는 판시사항(쟁점) + 요지 앞부분, 조문은 본문 앞부분 (issue가 편·장 경로라 쓸모없음)."""
    body = d["text"] if d["id"].startswith("st-") else f"{d['issue']} / {d['text']}"
    return re.sub(r"\s+", " ", body)[:limit]


def select_docs(question, contexts, n, retries=3, refs=False):
    """반환: (고른 문서 — 원래 순서 유지, 응답 원문, usage). 번호를 못 읽으면 앞에서 n개."""
    lines = []
    for i, d in enumerate(contexts, 1):
        tags = f" (검색 출처: {', '.join(d['_for'])})" if d.get("_for") else ""
        ref = f" [참조조문: {_refs(d, 120)}]" if refs and d.get("refs") else ""
        lines.append(f"({i}) [{d['source']}] {d['title']}{tags}{ref}\n{_summary(d)}")
    prompt = f"{SELECT.format(n=n)}\n\n[후보 자료]\n" + "\n".join(lines) + f"\n\n[문제]\n{question}"
    text, usage = "", {}
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=8000,
                messages=[{"role": "user", "content": prompt}], extra_body={"usage": {"include": True}},
            )
            text, usage = res.choices[0].message.content or "", (res.usage.model_dump() if res.usage else {})
            found = PICKED.findall(text)
            if found:
                picked = []  # 모델이 쓴 순서대로 n개까지 (번호순으로 자르면 뒤쪽 지문별 자료가 잘림)
                for x in map(int, re.findall(r"\d+", found[-1])):
                    if 1 <= x <= len(contexts) and x not in picked:
                        picked.append(x)
                if picked:
                    return [contexts[i - 1] for i in sorted(picked[:n])], text, usage
        except Exception as e:
            text = f"ERROR: {e}"
            time.sleep(2 ** attempt)
    return contexts[:n], "[선택 실패 → 앞에서 n개]\n" + text, usage


ANSWER = re.compile(r"정답\s*[:：]?\s*([1-5①②③④⑤])")
CIRCLED = {"①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5}


def parse_answer(text):
    found = ANSWER.findall(text or "")
    if not found:
        return None
    a = found[-1]
    return CIRCLED.get(a) or int(a)


EXPAND = (
    "다음 변호사시험 문제를 풀지 말고, 검색에 쓸 수 있도록 각 지문(또는 보기)의 핵심 법적 쟁점과 "
    "적용될 법조문·판례 법리를 지문마다 한두 문장으로 정리하세요. 정답은 쓰지 마세요.\n\n[문제]\n"
)


def expand(question, retries=3):
    """법리 추론형 쿼리 확장 (Bar Exam QA, arXiv 2505.03970). 반환: (확장 텍스트, usage)"""
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": EXPAND + question}],
                temperature=0.0, max_tokens=8000, extra_body={"usage": {"include": True}},
            )
            return res.choices[0].message.content or "", (res.usage.model_dump() if res.usage else {})
        except Exception:
            if attempt == retries - 1:
                return "", {}
            time.sleep(2 ** attempt)


def ask(question, contexts=None, temperature=0.0, retries=3, style="plain", note=None, refs=False):
    """반환: (예측 답 1~5 또는 None, 원문 응답, usage dict). style: plain(기본) / aligned(지문별 근거 정렬)
    note: aligned 프롬프트에서 [문제] 앞에 넣는 안내 (--recheck의 재검토 안내, 원문 대조표)
    refs: aligned 프롬프트에서 판례마다 참조조문을 보여 주고 '근거 법률이 다르면 쓰지 말 것' 규칙을 더한다"""
    aligned = style == "aligned"
    user = build_prompt_aligned(question, contexts, note, refs) if aligned else build_prompt(question, contexts)
    messages = [
        {"role": "system", "content": (SYSTEM_ALIGNED_REFS if refs else SYSTEM_ALIGNED) if aligned else SYSTEM},
        {"role": "user", "content": user},
    ]
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=temperature, max_tokens=16000,
                extra_body={"usage": {"include": True}},
            )
            text = res.choices[0].message.content
            usage = res.usage.model_dump() if res.usage else {}
            pred = parse_answer(text)
            # 응답이 중간에 끊겨 '정답: N'이 없으면 한 번 더 시도
            if pred is None and attempt < retries - 1:
                continue
            return pred, text, usage
        except Exception as e:
            if attempt == retries - 1:
                return None, f"ERROR: {e}", {}
            time.sleep(2 ** attempt)
