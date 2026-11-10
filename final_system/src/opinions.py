"""전합 판결의 다수의견, 헌재 결정의 법정의견만 남긴다 (legalAI 레포 barexam/opinions.py 이식).

Keep only the majority opinion in decision summaries.

Summaries interleave opinions under markers such as [다수의견], [대법관 甲의 반대의견],
(소수의견) or, in Constitutional Court summaries, a line "재판관 甲의 반대의견". A
marker holds until the next one, and a later issue of the case returns to the
court's opinion, so "[7][다수의견]…[반대의견]…[8]…" keeps [7] and [8]. The
Constitutional Court needs its own rule, see ``court_opinion_text``.
"""
from __future__ import annotations

import re
from typing import Callable

_DROP = re.compile(r"반대|별개|소수|보충")
_KEEP = re.compile(r"다수|법정")

# A bracketed label ending in 의견, up to a sentence's end so prose stays out of it.
_BRACKET = re.compile(r"[\[【(〈<［][^\]】)〉>］\n.]{0,90}?의견\s*\d*\s*[\]】)〉>］]")
_COLON = re.compile(r"^[ \t]*(?:다수|소수|반대)의견[ \t]*\d*[ \t]*:", re.M)
_CONST_HEADER = re.compile(
    r"^[ \t]*(?:(?:\d{1,2}\.|[가-하]\.|\(\d+\))[ \t]*)?\(?[^\n]{0,40}?재판[관장][^\n]{0,120}?의견"
    r"(?:\([^)\n]*\))?\)?[ \t]*$",
    re.M,
)
# In 헌재 reasons a heading may run straight into its text: "5. 재판관 甲의 반대의견 가. 다수의견은".
_CONST_REASON_HEADER = re.compile(
    r"^[ \t]*(?:\d{1,2}\.|[가-하]\.|\(\d+\))?[ \t]*재판[관장][^\n.]{0,120}의견(?!일치|이\s*일치)", re.M
)
_CONST_REASON_SENTENCE = re.compile(r"[^.\n]{0,200}의견[^.\n]{0,60}외에는?[^.\n]{0,80}일치[^.\n]*\.")
_VOTE = re.compile(r"(한정위헌|일부위헌|전부위헌|위헌|한정합헌|합헌|각하|기각|일부인용|전부인용|인용|헌법불합치)")
_VOTE_GROUP = {"한정위헌": "위헌", "일부위헌": "위헌", "전부위헌": "위헌", "한정합헌": "합헌",
               "일부인용": "인용", "전부인용": "인용"}
_OUTCOMES = (
    ("헌법불합치", r"헌법에\s*합치되지\s*아니"),
    ("합헌", r"헌법에\s*위반되지\s*아니"),
    ("위헌", r"헌법에\s*위반된다"),
    ("각하", r"각하"),
    ("기각", r"기각"),
    ("인용", r"취소|확인한다"),
)
_ISSUE = re.compile(r"\[(\d{1,2})\]|^[ \t]*(\d{1,2})\.(?=\s)|^[ \t]*([가-하])\.(?=\s)", re.M)
_HANGUL_ORDER = "가나다라마바사아자차카타파하"

# 전합 reasons state any separate opinion right after the holding, then print them.
_REASONS_END = re.compile(
    r"이 (?:판결|결정)[에은는]+[^.]{0,200}의견[^.]{0,120}외에는[^.]{0,60}일치[^.]*\.(?:[^.\n]{0,120}있다\.)?"
)


def _issue_number(match: re.Match) -> tuple[str, int]:
    bracket, digit, letter = match.groups()
    if bracket:
        return "bracket", int(bracket)
    if digit:
        return "digit", int(digit)
    return "letter", _HANGUL_ORDER.index(letter) + 1


def _vote_kind(label: str) -> str | None:
    """The disposition a Constitutional Court opinion argues for, e.g. 위헌, or None."""
    found = _VOTE.findall(re.sub(r"\([^)]*\)", "", label))
    return _VOTE_GROUP.get(found[-1], found[-1]) if found else None


def ruling_outcomes(ruling: str) -> set[str]:
    """Dispositions stated in a Constitutional Court 주문."""
    return {outcome for outcome, pattern in _OUTCOMES if re.search(pattern, ruling)}


def _strip_opinions(text: str, markers: list[re.Match], verdict: Callable[[re.Match], bool | None]) -> str:
    """Remove opinion sections. ``verdict`` says True to keep a marker's section,
    False to drop it, and None for a marker that does not start a section."""
    events = sorted([(m.start(), "opinion", m) for m in markers] + [(m.start(), "issue", m) for m in _ISSUE.finditer(text)],
                    key=lambda e: (e[0], e[1] == "issue"))
    kept: list[str] = []
    keep, pos, skip_to = True, 0, 0
    last_issue: dict[str, int] = {}
    for start, kind, match in events:
        if start < skip_to:  # e.g. the "2." inside a numbered header
            continue
        if kind == "issue":
            scheme, number = _issue_number(match)
            if not keep and last_issue.get(scheme, 0) >= 1 and number == last_issue[scheme] + 1:
                keep, pos = True, start
            if keep:
                last_issue[scheme] = number
            continue
        section = verdict(match)
        if section is None:
            continue
        if keep:
            kept.append(text[pos:start])
        keep, pos, skip_to = section, match.end(), match.end()
    if keep:
        kept.append(text[pos:])
    return "\n".join(part.strip() for part in kept if part.strip())


def majority_text(text: str) -> str:
    """A 대법원 summary without non-majority opinions. Text with no marker is returned as is."""
    markers = [*_BRACKET.finditer(text), *_COLON.finditer(text)]

    def verdict(match: re.Match) -> bool | None:
        if _DROP.search(match[0]):
            return False
        return True if _KEEP.search(match[0]) else None

    if all(verdict(m) is None for m in markers):
        return text
    return _strip_opinions(text, markers, verdict)


def court_opinion_text(text: str, ruling: str) -> str:
    """A 헌재 summary reduced to the court's opinion (법정의견).

    Unlabeled text is the court's own, so when it comes first every labeled opinion is
    set aside: a labeled 위헌의견 may hold a majority of votes yet miss the six that a
    ruling of unconstitutionality needs. When the summary is nothing but labeled
    opinions, the one agreeing with the 주문 stands for the court; if none agrees, only
    the opinions labeled as separate are removed.
    """
    markers = sorted([*_BRACKET.finditer(text), *_COLON.finditer(text), *_CONST_HEADER.finditer(text)],
                     key=lambda m: m.start())
    markers = [m for m in markers if _DROP.search(m[0]) or _KEEP.search(m[0]) or "재판" in m[0] or _vote_kind(m[0])]
    # Overlapping matches come from one header read by two patterns.
    distinct = [m for i, m in enumerate(markers) if not i or m.start() >= markers[i - 1].end()]
    if not distinct:
        return text

    opening = _ISSUE.sub("", text[: distinct[0].start()]).strip()
    labeled_only = len(opening) < 5
    winners = ruling_outcomes(ruling)
    agrees = any(_vote_kind(m[0]) in winners and not _DROP.search(m[0]) for m in distinct)

    def verdict(match: re.Match) -> bool:
        if _DROP.search(re.sub(r"\([^)]*\)", "", match[0])):
            return False
        if _KEEP.search(match[0]):
            return True
        if not labeled_only:
            return False
        return _vote_kind(match[0]) in winners if agrees else True

    return _strip_opinions(text, distinct, verdict) or text


def majority_reasons(text: str) -> str:
    """Cut the separate opinions printed after an en banc holding, when it announces them."""
    found = _REASONS_END.search(text)
    return text[: found.end()] if found else text


def court_reasons(text: str, ruling: str) -> str:
    """헌재 reasons reduced to the court's opinion, by the rules of ``court_opinion_text``:
    separate opinions go, and an opinion on the disposition stays only if the 주문 agrees.
    Reasons that open with facts and the issue cannot be labeled-only, so the text
    before the first heading always stays. Old reasons with no heading are cut at the
    sentence announcing the separate opinions, when there is one."""
    heads = list(_CONST_REASON_HEADER.finditer(text))
    if not heads:
        found = _CONST_REASON_SENTENCE.search(text)
        return text[: found.end()] if found else text

    winners = ruling_outcomes(ruling)
    kinds = [_vote_kind(m[0]) for m in heads]
    agrees = any(kind in winners and not _DROP.search(m[0]) for kind, m in zip(kinds, heads))

    def stays(match: re.Match, kind: str | None) -> bool:
        if _DROP.search(re.sub(r"\([^)]*\)", "", match[0])):
            return False
        return kind is None or not agrees or kind in winners

    kept = [text[: heads[0].start()]]
    ends = [m.start() for m in heads[1:]] + [len(text)]
    kept += [text[m.start() : end] for m, kind, end in zip(heads, kinds, ends) if stays(m, kind)]
    joined = "\n".join(part.strip() for part in kept if part.strip())
    found = _CONST_REASON_SENTENCE.search(joined)
    return joined[: found.end()] if found else joined

