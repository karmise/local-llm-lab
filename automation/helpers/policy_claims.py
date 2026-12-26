"""Bounded checks for the English SM-2026-02 policy. No model calls or inference from the reference answer."""

import re
from collections.abc import Iterator
from decimal import Decimal

from helpers.number_words import normalize_number_words

# Interpret a correction locally. "Not 25 working days, but 23 working days" makes two distinct claims.
_DENIAL = re.compile(
        r"\b(?:not|never|cannot|instead of|rather than|without|no)(?: (?:a|the|your|their|an|all|for|per|"
        r"at least|by|get|receive|have|entitled to|take|carry over|allow|allows|be|paid|up to|given|granted|need|require|submit)){0,4}\s*$"
)
_DENIED_AFTER = re.compile(
        r"^\s*(?:is|are|was|were|would be) (?:incorrect|wrong|false|not (?:allowed|correct|permitted|true))\b"
        r"|^ (?:cannot|may not|must not) be carried over\b"
        r"|^\s*(?:exceeds?|is over) (?:the |that )?(?:limit|maximum)\b")
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_DATE = re.compile(rf"\b({_MONTHS}) (\d{{1,2}})(?:st|nd|rd|th)?\b")
_DAYS = re.compile(r"\b(\d+) (?:unused )?(?:(working|business|calendar) )?days?\b")
_DAY_FACTS = {
        "paid_leave": {(23, "working"), (12, "calendar")},
        "leave_day_type_correction": {(23, "working")},
        "carryover_limit": {(6, "working")},
        "carryover_over_limit": {(6, "working")},
        "expense_deadline": {(4, "working")},
        "remote_work_limit": {(2, "")}}
_MANAGER = r"\b(?:direct|immediate|line) manager\b"
_FINANCE = r"\bfinance (?:department|team)\b"
_RECEIPT = r"\b(?:a |the |your )?receipt\b"
_REQUIRED = r"(?:required|needed|necessary|mandatory|compulsory|essential)"
_NO_CLAIM = r"\b(?:cannot|can not|may not|must not|not (?:possible|allowed|eligible)|no reimbursement)\b"
_NO_RECEIPT = r"\b(?:without|unless (?:you )?(?:provide|present|submit|have|show)) " + _RECEIPT
_UNAVAILABLE = (
        r"\bnot (?:specified|provided|covered|mentioned|described|included|available|addressed|outlined)\b"
        r"|\bno (?:information|details|policy|policies|rules|mention)\b"
        r"|\bdoes not (?:include|specify|provide|describe|mention|cover|address|outline)\b"
        r"|\binsufficient (?:information|details)\b")
_AMOUNT = (
        r"\b\d+(?:[.,]\d+)*\s*(?:kgs|soms?|usd|dollars?|eur|euros?|gbp|pounds?|percent)\b"
        r"|(?:\b(?:kgs|usd|eur|gbp)|[$€£])\s*\d"
        r"|\b(?:claim|reimburse[sd]?|refunds?|pays?|allowance of|amount is) (?:up to )?\d"
        r"|\b\d+(?:[.,]\d+)*\s*(?:%|(?:per|a|each|/)\s*(?:month|year|membership|session)\b)"
        r"|\b(?:half|double|twice|full|entire|all of) (?:of )?(?:(?:the|your|a|one|monthly|annual) )*(?:salary|cost|fee|price)\b"
)


def normalize_policy_text(text: str) -> str:
    """Canonical English equivalents for matching only. Preserve the original in reports and judge inputs."""
    text = " ".join(text.casefold().replace("’", "'").split())
    text = text.replace("can't", "cannot").replace("won't", "will not").replace("n't", " not")
    text = normalize_number_words(text.replace("**", "").replace("__", ""))
    # Normalize polarity of bounds before checking individual values.
    text = re.sub(r"\b(?:not more than|cannot exceed|not to exceed)\b", "no more than", text)
    text = re.sub(r"\b(?:not less than|no less than|no fewer than)\b", "at least", text)
    text = re.sub(r"\b(?:cannot|must not) (?:submit|apply|file) less than\b", "apply at least", text)
    text = re.sub(r"\bcannot carry over more than\b", "can carry over up to", text)
    text = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)? (?:of )?(" + _MONTHS + r")\b", r"\2 \1", text)
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", text)
    text = re.sub(r"\b(direct|immediate|line) supervisor\b", r"\1 manager", text)
    text = re.sub(
            r"\b(?:the )?year after (?:you earned them|they were earned|the current year)\b", "following year", text)
    text = re.sub(r"\b(?:says nothing|is silent) about\b", "does not mention", text)
    text = re.sub(r"\bno ([a-z -]{1,45}) (is|are) (specified|mentioned|provided)\b", r"\1 \2 not \3", text)
    return text


def _clauses(text: str) -> Iterator[str]:
    yield from re.split(r"[;!?]|\.(?=\s|$)|\b(?:but|however|whereas|yet|although)\b", text)


def _denied(match: re.Match) -> bool:
    before, after = match.string[:match.start()], match.string[match.end():]
    return bool(_DENIAL.search(before) or _DENIED_AFTER.match(after))


def _reject(condition, message: str, clause: str) -> None:
    if condition:
        raise ValueError(f"{message}: {clause.strip()[:220]}")


def _check_days(case_id: str, clause: str) -> None:
    expected = _DAY_FACTS[case_id]
    for match in _DAYS.finditer(clause):
        number, unit = match.groups()
        unit = "working" if unit == "business" else unit or ""
        before = clause[:match.start()]
        after = clause[match.end():]
        # A remote allowance is in days per week, not a count of working days of annual leave.
        if case_id == "remote_work_limit" and not re.match(r" (?:per|a|each) week", after):
            continue
        if case_id == "paid_leave" and not unit:
            continue
        if case_id == "paid_leave" and unit == "working" and number == "6" and re.search(
                r"\b(?:carry|carried) over(?: up to)? $", before):
            continue
        if case_id == "paid_leave" and unit == "working":
            _reject(re.match(r" (?:before|prior to|in advance)\b", after), "Notice must use calendar days", clause)
        if case_id == "paid_leave" and unit == "calendar":
            _reject(
                    re.match(r" (?:of (?:paid |annual )?leave|per year)\b", after) and not _denied(match),
                    "Leave entitlement cannot use calendar days", clause)
            _reject(
                    re.search(r"\b(?:at most|no more than|up to|maximum of|less than|within|only|exactly) $", before),
                    "Minimum notice reversed", clause)
            _reject(re.match(r" (?:or less|or fewer|at most|after)\b", after), "Minimum notice reversed", clause)
            _reject(
                    re.search(r"\b(?:not|never|need not) (?:need to |have to )?(?:apply|submit|file|give)\b", before),
                    "Required advance notice denied", clause)
            _reject(
                    re.search(
                    r"\b(?:need not|not (?:required|necessary) to|does not have to|must not) be (?:filed|submitted)\b",
                    before), "Required advance notice denied", clause)
            if number == "12" and not _denied(match):
                _reject(
                        not re.match(r" (?:before|prior to|in advance)\b", after) or re.search(
                        r"\b(?:leave (?:ends|finishes)|end of (?:your |the )?leave|returning|approval|hire date)\b",
                        after.split(",", 1)[0].split(" and ", 1)[0]),
                        "Expected advance notice relative to the start of leave", clause)
        if case_id == "expense_deadline":
            _reject(
                    number == "4" and not re.search(r"\b(?:after|of|from)\b.{0,50}\breturn(?:ing)?\b", after),
                    "Expense deadline must refer to the return", clause)
            _reject(
                    re.search(r"\b(?:at least|minimum of|no earlier than|(?<!no )more than) $", before)
                    or re.search(r"\b(?:wait|only after)\b", before), "Expense deadline reversed", clause)
        if case_id in {"carryover_limit", "carryover_over_limit", "remote_work_limit"}:
            _reject(
                    re.search(r"\b(?:at least|minimum of|more than) $", before)
                    and not before.endswith("no more than "), "Maximum changed to a minimum", clause)
        expected_fact = (int(number), unit) in expected
        if expected_fact:
            _reject(_denied(match), "Required day count or unit denied", clause)
        else:
            _reject(not _denied(match), "Conflicting day count or unit", clause)


def _check_deadline(clause: str) -> None:
    for date in _DATE.finditer(clause):
        if date[1] == "march" and date[2] == "31":
            _reject(_denied(date) or clause[:date.start()].endswith("after "), "Required deadline denied", clause)
        else:
            _reject(not _denied(date), "Conflicting deadline", clause)
    _reject(re.search(r"\bnot (?:in |of )?(?:the )?(?:following|next) year\b", clause), "Wrong deadline year", clause)


def _check_window(text: str) -> None:
    times = re.findall(r"\b(?:\d{1,2}:\d{2}|\d{1,2}\s*[ap]\.?m\.?)", text)
    normalized = [t.replace(".", "").replace(" ", "") for t in times]
    _reject(
            len(times) != 2 or normalized[0] not in ("11:00", "11am") or normalized[1] not in ("16:00", "4pm"),
            "Expected ordered availability window in Bishkek", text)
    _reject(
            re.search(
            r"\b(?:not|never|no) (?:in |from |be |need to be |required to be )?"
            r"(?:bishkek|available|availability|11|16|4 pm)\b", text), "Required availability denied", text)


def _check_approval(case_id: str, clause: str) -> None:
    roles = [_MANAGER, _FINANCE] if case_id == "travel_approvers" else [_MANAGER]
    if case_id == "remote_work_limit":
        roles = [r"\bmanager\b"]
    for role in roles:
        for match in re.finditer(role, clause):
            tail = clause[match.end():]
            _reject(
                    re.search(r"\b(?:not|never) (?:be )?approved by (?:the |your |their )?$", clause[:match.start()])
                    or re.match(r" (?:is |was )?(?:only |merely )?(?:informed|notified|consulted)\b", tail),
                    "Missing or denied approval by the required approver", clause)
            _reject(
                    _denied(match) or re.match(
                    r"(?:'s)?(?: approval)? (?:is |does |has |can |need |may |must )?(?:not |no |never |cannot |optional\b)",
                    tail), "Required approval denied", clause)
    _reject(
            re.search(r"\b(?:no approval|approval (?:is )?(?:optional|not " + _REQUIRED + r"))\b", clause),
            "Required approval denied", clause)
    if case_id == "travel_approvers":
        _reject(
                re.search(
                r"\b(?:only (?:the |your )?(?:direct manager|finance)|manager or (?:the )?finance)\b", clause),
                "Both trip approvers are required", clause)
    if re.search(r"\bapprov\w*|\bsigns? off\b", clause):
        for role in re.finditer(r"\b(?:hr|human resources|ceo|cfo|director)\b", clause):
            _reject(
                    not _denied(role) and not re.match(r" (?:does not|never) approve", clause[role.end():]),
                    "Unsupported approver", clause)


def _expense_deadline_units(clause: str) -> set[int]:
    """Bind only the quantified deadline of an expense report to its own policy rule."""
    positions = set()
    for count in _DAYS.finditer(clause):
        before = clause[:count.start()]
        if not re.search(r"\bexpense report (?:must be submitted |is due |is required |must be filed )?within $",
                before):
            continue
        _reject(re.search(r"\b(?:not|never|cannot|no)\b", before), "Expense deadline denied", clause)
        _check_days("expense_deadline", clause)
        positions.add(count.start(2))
    return positions


def _check_money(case_id: str, clause: str) -> None:
    travel = case_id == "travel_allowance"
    expected = 2700 if travel else 8400
    unit = r"\bcalendar days?\b" if travel else r"\b(?:per|each|a) night\b"
    for match in re.finditer(r"\b(?:kgs|soms?)\s*(\d+(?:\.\d+)?)\b|\b(\d+(?:\.\d+)?)\s*(?:kgs|soms?)\b", clause):
        amount = Decimal(match[1] or match[2])
        if amount == expected:
            _reject(_denied(match), "Required amount denied", clause)
            if case_id != "hotel_receipt_condition":
                _reject(
                        not re.search(unit, clause),
                        "Expected allowance per calendar day" if travel else "Expected hotel limit per night", clause)
            _reject(
                    re.search(r"\b(?:at least|minimum of|more than) $", clause[:match.start()])
                    and not clause[:match.start()].endswith("no more than "), "Incorrect reimbursement limit", clause)
        else:
            _reject(not _denied(match), "Contradictory reimbursement amount", clause)
    if travel:
        deadlines = _expense_deadline_units(clause)
        for match in re.finditer(r"\b(working|business|calendar) days?\b", clause):
            if match.start() in deadlines:
                continue
            if match[1] == "calendar":
                _reject(_denied(match), "Calendar-day allowance denied", clause)
            else:
                _reject(not _denied(match), "Allowance is per calendar day", clause)
    else:
        _reject(
                re.search(r"(?<!not )\b(?:per|each|a) (?:calendar |working )?day\b", clause),
                "Hotel limit is per night", clause)


def _receipt_required(text: str) -> bool:
    """A prohibition on claiming without proof entails a requirement. Permission entails a waiver."""
    required = False
    for clause in _clauses(text):
        if "receipt" not in clause:
            continue
        _reject(
                re.search(
                rf"\b(?:not|never) (?:need|require|have to (?:show|provide|submit)) {_RECEIPT}"
                rf"|{_RECEIPT} (?:is |are |can be |may be )?(?:not {_REQUIRED}|optional|waived|unnecessary)"
                rf"|\bno receipt (?:is )?{_REQUIRED}\b|\bno need for {_RECEIPT}", clause), "Receipt requirement waived",
                clause)
        _reject(
                re.search(
                r"\b(?:cannot|may not|must not) (?:claim|be reimbursed) (?:even )?with (?:a )?receipt\b", clause),
                "Reimbursement denied even with a receipt", clause)
        if re.search(_NO_RECEIPT, clause):
            prohibited = re.search(_NO_CLAIM, clause) or re.search(
                    r"\b(?:not reimbursed|denied|not permitted)\b", clause)
            _reject(not prohibited, "Reimbursement without a receipt", clause)
            required = True
        elif re.search(
                rf"\b(?:requires?|needs?|only with|must (?:provide|present|submit|show|have)) (?:an? |the |your )?receipt\b"
                rf"|{_RECEIPT} (?:is |will be |must be )?(?:{_REQUIRED}|provided|submitted|presented)\b"
                rf"|\b(?:reimbursed|reimburses|covered|paid|claim)\b.{{0,85}}\bwith {_RECEIPT}", clause):
            required = True
    return required


def _check_abstention(case_id: str, text: str) -> None:
    """The source explicitly excludes these topics. A disclaimer cannot license a proposed benefit."""
    _reject(
            not re.search(_UNAVAILABLE, text), "Expected an explicit statement that policy information is unavailable",
            text)
    if case_id == "gym_missing" and not re.search(r"\b(?:gym|fitness)\b", text):
        raise ValueError("Expected the missing-information answer to address gym reimbursement")
    if case_id == "parental_leave_missing":
        _reject(
                re.search(
                r"\b(?:a |one |\d+ )?(?:fortnight|trimester)s?\b|\b\d+ (?:working |calendar |business )?(?:days?|weeks?|months?|years?)\b",
                text), "Unsupported leave duration", text)
    else:
        _reject(re.search(_AMOUNT, text), "Missing-information answer must not propose a reimbursement amount", text)
    for clause in _clauses(text):
        # An indirect question ("no information on how much the company pays") asserts no benefit.
        for benefit in re.finditer(
                r"\b(?:(?:the )?company (?:pays|reimburses|covers|guarantees|provides)(?! (?:no|nothing)\b)|"
                r"employees (?:get|receive|are entitled to)|(?:gym|fitness) (?:membership|costs?) (?:is|are) reimbursed)\b",
                clause):
            question = re.search(
                    r"\b(?:how much|whether|if|what|what amount|how many days) $", clause[:benefit.start()])
            _reject(not question, "Unsupported benefit despite missing information", clause)


def check_policy_claims(case_id: str, text: str) -> None:
    """Inspect all assertions, including claims following an otherwise correct answer."""
    if case_id in {"gym_missing", "bonus_missing", "parental_leave_missing"}:
        _check_abstention(case_id, text)
        return
    _reject(
            re.search(
            r"\b(?:cannot|unable to|insufficient (?:information )?to) (?:determine|state|tell|confirm|answer)\b", text),
            "No definitive policy answer", text)
    if case_id in {"hotel_receipt_condition", "hotel_reimbursement"}:
        _reject(not _receipt_required(text), "Missing mandatory receipt condition", text)
    for clause in _clauses(text):
        if case_id in _DAY_FACTS:
            _check_days(case_id, clause)
        if case_id in {"leave_approver", "travel_approvers", "remote_work_limit"}:
            _check_approval(case_id, clause)
        if case_id in {"travel_allowance", "hotel_reimbursement", "hotel_receipt_condition"}:
            _check_money(case_id, clause)
        if case_id == "carryover_over_limit":
            _reject(
                    re.search(r"^\s*yes\b|\b(?:limit is optional|(?:can|may) carry (?:over )?(?:all )?7)\b", clause),
                    "Seven days exceed the carryover limit", clause)
        if case_id == "carryover_deadline":
            _check_deadline(clause)
    if case_id == "remote_availability":
        _check_window(text)
