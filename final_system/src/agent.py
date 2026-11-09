"""지문별 판정 구조 (--solver item).

한 번에 정답 번호를 고르게 하는 대신
  1) 문제를 발문·지문(①~⑤ 또는 ㄱ~ㅁ)·선지로 분해하고
  2) 지문마다 LLM이 ○/× 와 확신도만 판정하게 한 뒤 (발문의 '옳지 않은 것' 같은 극성은 알려주지 않음)
  3) 선지 선택은 코드가 한다 (각 선지가 요구하는 ○/× 와 판정 확률의 로그우도 합이 최대인 선지).
  4) 판정이 어느 선지와도 딱 맞지 않으면(지문 판정 오류가 섞였다는 신호) 기존 방식으로 문제 전체를 다시 푼다.

오답 분석에서 나온 '이유는 맞는데 ○/×를 반대로 붙임', '옳지 않은 것을 찾다 극성을 뒤집음',
'ㄱㄴㄷ 조합 계산 실수'를 구조적으로 없애려는 것이다.
형식이 다른 문제(빈칸·보기 연결 등)는 기존 llm.ask 로 푼다.
"""
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor

from llm import MODEL, ask, client

# 선지 표시는 줄 처음이나 탭 뒤에 온다 ('위 ④의 상황에서' 같은 본문 속 언급과 구분)
CHOICE = re.compile(r"(?:^|(?<=[\n\t]))[①②③④⑤]")


def _split_choices(question):
    """마지막 ①~⑤ 연속 블록을 선지로 본다 (사례 속 계약서 조항도 ①②로 시작할 수 있음). 반환: (본문, [선지 5개]) 또는 None"""
    marks = list(CHOICE.finditer(question))
    for i in range(len(marks) - 5, -1, -1):
        if "".join(m.group() for m in marks[i:]) == "①②③④⑤":
            ends = [m.start() for m in marks[i + 1:]] + [len(question)]
            return question[: marks[i].start()], [question[m.end():e].strip() for m, e in zip(marks[i:], ends)]
    return None


ITEM = re.compile(r"(?:^|\n)\s*([ㄱㄴㄷㄹㅁㅂㅅ])\.\s*")
NEG = re.compile(r"옳지\s*않은|틀린\s*것|잘못된\s*것|아닌\s*것|않는\s*것|부적절한\s*것|없는\s*것")
MARK = re.compile(r"([ㄱㄴㄷㄹㅁㅂㅅ])\s*\(\s*([○×OXox])\s*\)")
LABEL = re.compile(r"[ㄱㄴㄷㄹㅁㅂㅅ]")
CONF = {"상": 0.9, "중": 0.72, "하": 0.55}


def parse(question):
    """반환: dict(kind, stem, items={라벨: 지문}, choices={1..5: 요구 판정 {라벨: True/False}}, neg) 또는 None.

    kind  single  ①~⑤ 자체가 지문 ('옳은/옳지 않은 것은?')
          set     ㄱ~ㅁ 지문 + 선지는 라벨 묶음 ('모두 고른 것은?')
          ox      ㄱ~ㅁ 지문 + 선지는 ㄱ(○), ㄴ(×) 조합
    """
    split = _split_choices(question)
    if not split:
        return None
    body, choice_texts = split

    parts = ITEM.split(body)
    stem = parts[0].strip()
    items = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    segs = re.split(r"(?<=\?)", stem)  # 사례 속 대사("누구야?")와 발문을 구분
    q_line = next((s for s in reversed(segs) if re.search(r"것은\s*\?", s)),
                  next((s for s in reversed(segs) if "?" in s), stem))
    neg = bool(NEG.search(q_line))

    if not items:
        if not re.search(r"것은\s*\?", q_line):
            return None
        labels = list("①②③④⑤")
        items = dict(zip(labels, choice_texts))
        target = not neg
        # 선지 n은 '지문 n이 target이다'만 요구한다. 나머지 지문은 반대일 것을 약하게 요구하지 않는다(정답이 하나라는 가정은 argmax로 충분)
        choices = {n + 1: {labels[n]: target} for n in range(5)}
        return dict(kind="single", stem=stem, items=items, choices=choices, neg=neg)

    choices = {}
    if any(MARK.search(c) for c in choice_texts):
        for n, c in enumerate(choice_texts, 1):
            choices[n] = {lab: m in "○Oo" for lab, m in MARK.findall(c)}
        kind = "ox"
    else:
        for n, c in enumerate(choice_texts, 1):
            if re.sub(r"[ㄱ-ㅅ,\s]", "", c):  # 라벨 외 문자가 있으면 다른 형식
                return None
            chosen = set(LABEL.findall(c))
            target = not neg
            choices[n] = {lab: (target if lab in chosen else not target) for lab in items}
        kind = "set"
    if not all(choices.values()) or any(lab not in items for ch in choices.values() for lab in ch):
        return None
    return dict(kind=kind, stem=stem, items=items, choices=choices, neg=neg)


SYSTEM = (
    "당신은 대한민국 변호사시험 선택형 문제의 지문 하나를 판정하는 법률 전문가입니다. "
    "[문제]의 발문과 사례는 맥락일 뿐이며, [판정할 지문] 하나만 판단합니다. "
    "발문이 '옳지 않은 것'을 묻더라도 신경 쓰지 말고, 이 지문의 서술 자체가 판례·법령에 비추어 옳으면 ○, 틀리면 × 입니다. "
    "발문이 특정 견해나 기준(예: 견해(1)에 합치하는지, 무엇에 해당하는지)을 제시하면 그 기준에 부합할 때 ○ 입니다. "
    "출제자는 판례·조문 문구의 일부(주체, 요건, 적극/소극, 원칙/예외, 기간·숫자, '반드시·언제나' 같은 한정어)를 바꿔 함정을 만듭니다. "
    "그럴듯하게 들려도 근거 문구와 하나하나 대조해 바뀐 부분이 없을 때만 ○로 판정하세요. "
    "참고자료가 근거가 되면 번호와 핵심 문구를 그대로 인용하세요. 반대의견·소수의견은 판례의 결론이 아닙니다. "
    "마지막 두 줄은 반드시 다음 형식으로 쓰세요.\n판정: ○ 또는 ×\n확신: 상, 중, 하 중 하나"
)
VERDICT = re.compile(r"판정\s*[:：]\s*\**\s*([○×OX]|옳음|틀림)")
CONFIDENCE = re.compile(r"확신\s*[:：]\s*\**\s*(상|중|하)")


def _context_block(contexts):
    if not contexts:
        return ""
    lines = ["[참고자료]"]
    for i, d in enumerate(contexts, 1):
        lines.append(f"({i}) [{d['source']}] {d['title']}\n{d['text']}")
    return "\n".join(lines) + "\n\n"


def _cost(u):
    u = u or {}
    return u.get("cost") or (u.get("cost_details") or {}).get("upstream_inference_cost") or 0


def judge(stem, label, text, contexts, retries=3):
    """반환: (p_true 0~1, 판정 원문, 비용). 판정을 못 읽으면 p_true=0.5."""
    prompt = f"{_context_block(contexts)}[문제]\n{stem}\n\n[판정할 지문]\n{label}. {text}"
    cost, out = 0.0, ""
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=8000,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                extra_body={"usage": {"include": True}},
            )
            cost += _cost(res.usage.model_dump() if res.usage else {})
            out = res.choices[0].message.content or ""
            v = VERDICT.findall(out)
            if v:
                c = CONFIDENCE.findall(out)
                p = CONF[c[-1]] if c else CONF["중"]
                return (p if v[-1] in ("○", "O", "옳음") else 1 - p), out, cost
        except Exception as e:
            out = f"ERROR: {e}"
            time.sleep(2 ** attempt)
    return 0.5, out, cost


def choose(parsed, p_true):
    """각 선지가 요구하는 판정의 로그우도 합이 최대인 선지. 반환: (선지, 점수표, 판정과 완전히 일치하는 선지가 있었는지)"""
    eps = 1e-3
    scores = {}
    for n, req in parsed["choices"].items():
        scores[n] = sum(math.log(max(eps, p_true[lab] if want else 1 - p_true[lab])) for lab, want in req.items())
    best = max(scores, key=scores.get)
    hard = {lab: p >= 0.5 for lab, p in p_true.items()}
    consistent = [n for n, req in parsed["choices"].items() if all(hard[lab] == want for lab, want in req.items())]
    if parsed["kind"] == "single":
        consistent = consistent if len(consistent) == 1 else []
    return best, scores, bool(consistent)


RESOLVE = (
    "아래는 같은 문제의 지문을 하나씩 따로 판정한 결과입니다. 판정을 합치면 발문의 조건을 만족하는 선지가 없거나 여러 개입니다. "
    "판정이 흔들릴 만한 지문을 참고자료와 함께 다시 비교·검토해 후보 선지 중 최종 정답 하나를 고르세요. "
    "마지막 줄에 반드시 '정답: N' 형식으로 쓰세요."
)


def resolve(question, contexts, labels, results, candidates):
    """지문별 판정이 선지 하나로 모이지 않을 때만 부르는 비교 단계. 반환: (선지 또는 None, 원문, 비용)"""
    from llm import SYSTEM, build_prompt, parse_answer
    notes = "\n\n".join(f"[{lab} 판정]\n{text[-1200:]}" for lab, (_, text, _) in zip(labels, results))
    user = (f"{build_prompt(question, contexts or None)}\n\n[지문별 판정]\n{notes}\n\n"
            f"[후보 선지] {', '.join(map(str, candidates))}\n\n{RESOLVE}")
    cost, out = 0.0, ""
    for attempt in range(3):
        try:
            res = client.chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=12000,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                extra_body={"usage": {"include": True}},
            )
            cost += _cost(res.usage.model_dump() if res.usage else {})
            out = res.choices[0].message.content or ""
            pred = parse_answer(out)
            if pred:
                return pred, out, cost
        except Exception as e:
            out = f"ERROR: {e}"
            time.sleep(2 ** attempt)
    return None, out, cost


def solve(question, contexts, on_conflict="ask"):
    """run.py의 ask()와 같은 형태로 반환: (예측, 응답 텍스트, usage).

    on_conflict: 지문별 판정이 선지 하나로 모이지 않을 때
      ask      기존 방식(문제 전체를 한 번에)으로 다시 푼다 (시범 40문항에서 비교 단계보다 나았음)
      resolve  지문별 판정을 보여 주고 후보 선지 중 고르게 한다
      none     로그우도 최대 선지를 그대로 쓴다
    """
    parsed = parse(question)
    if parsed is None:
        pred, text, usage = ask(question, contexts or None)
        return pred, "[fallback]\n" + (text or ""), usage
    labels = list(parsed["items"])
    with ThreadPoolExecutor(len(labels)) as ex:
        results = list(ex.map(lambda lab: judge(parsed["stem"], lab, parsed["items"][lab], contexts), labels))
    p_true = {lab: r[0] for lab, r in zip(labels, results)}
    pred, scores, consistent = choose(parsed, p_true)
    cost = sum(r[2] for r in results)
    resolved = ""
    if not consistent and on_conflict == "ask":
        a_pred, a_text, a_usage = ask(question, contexts or None)
        cost += _cost(a_usage)
        resolved = f"\n===== 판정 불일치 → 기존 방식 =====\n{a_text}"
        pred = a_pred or pred
    elif not consistent and on_conflict == "resolve":
        # 확신도가 대부분 '상'이라 판정 하나 차이는 로그우도 약 2.2 차이 → 그 안의 선지를 후보로
        candidates = sorted(n for n, s in scores.items() if s >= scores[pred] - 2.3)
        if len(candidates) > 1:
            r_pred, r_text, r_cost = resolve(question, contexts, labels, results, candidates)
            cost += r_cost
            resolved = f"\n===== 비교 단계 (후보 {candidates}) =====\n{r_text}"
            if r_pred in candidates:
                pred = r_pred
    report = [f"[item:{parsed['kind']}] neg={parsed['neg']} consistent={consistent} resolved={bool(resolved)}",
              "판정: " + ", ".join(f"{lab}={'○' if p >= 0.5 else '×'}({p:.2f})" for lab, p in p_true.items()),
              "선지 점수: " + ", ".join(f"{n}={s:.2f}" for n, s in scores.items())]
    for lab, (_, text, _) in zip(labels, results):
        report.append(f"\n===== {lab} =====\n{text}")
    report.append(resolved)
    report.append(f"\n정답: {pred}")
    return pred, "\n".join(report), {"cost": cost}
