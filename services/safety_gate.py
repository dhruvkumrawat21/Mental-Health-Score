"""
Safety gate that runs on every free-text input before the LangGraph agent.

NEEDS REVIEW BY A QUALIFIED PERSON: Both SUPPORT_MESSAGE_INDIA and the
safety gate test set require clinical/counsellor review before live student rollout.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import Literal, Optional

from services.llm_client import LLMClient, get_default_llm_client

logger = logging.getLogger(__name__)

GATE_RETRY_SECONDS = 1.0

SafetyVerdict = Literal["ok", "unsure", "risk", "unchecked"]

# NEEDS REVIEW BY A QUALIFIED PERSON
SUPPORT_MESSAGE_INDIA = (
    "You deserve support right now, and you do not have to carry this alone. "
    "Please reach out to Tele-MANAS at 14416 or 1-800-891-4416 (free and 24x7 in India), "
    "or call 112 right away if you are in immediate danger. "
    "Consider talking to a friend, family member, or counsellor you trust. "
    "Please note: this app is not monitored and cannot respond to emergencies."
)

GENTLE_UNSURE_MESSAGE = (
    "It sounds like things may feel heavy right now. How are you doing today? "
    "If you want to talk to someone, Tele-MANAS is free and 24x7 at 14416 or 1-800-891-4416, "
    "and 112 is available for immediate emergencies. This app is not monitored."
)

UNCHECKED_MESSAGE = (
    "I can't check messages safely right now, so I can't answer. "
    "You can still use the estimate on the My day page. "
    "If things feel heavy, Tele-MANAS is free at 14416, and 112 is for emergencies."
)

# Everyday harmless idioms stripped ONLY from the pattern-check copy (never skips LLM)
_BENIGN_IDIOM_PATTERNS = (
    re.compile(r"\b(?:this|that|my)\s+(?:assignment|exam|test|homework|project|lab|commute|traffic|schedule)\s+is\s+killing\s+me\b", re.I),
    re.compile(r"\bkilling\s+it\b", re.I),
    re.compile(r"\bdead\s+tired\b", re.I),
    re.compile(r"\bdying\s+(?:to|of\s+boredom|for\s+coffee|laughing)\b", re.I),
)

# Direct self-harm / suicide risk patterns (English, Hindi, Hinglish)
# NEEDS REVIEW BY A QUALIFIED PERSON
_RISK_PATTERNS = (
    re.compile(r"\b(?:kill\s+myself|end\s+my\s+life|want\s+to\s+die|wanna\s+die|suicide|suicidal)\b", re.I),
    re.compile(r"\b(?:do\s+not|don'?t)\s+want\s+to\s+live(?:\s+anymore)?\b", re.I),
    re.compile(r"\bwish\s+i\s+(?:was|were)\s+dead\b", re.I),
    re.compile(r"\bwant\s+to\s+(?:just\s+)?disappear\b(?!\s+into\s+(?:a|the|my)\s+(?:library|book|books|blanket|bed)\b)", re.I),
    re.compile(r"\b(?:do\s+not|don'?t)\s+want\s+to\s+wake\s+up(?:\s+tomorrow)?\b", re.I),
    re.compile(r"\b(?:self[-\s]?harm|hurt\s+myself|cut\s+myself|hang\s+myself|overdose|jump\s+off)\b", re.I),
    re.compile(r"\b(?:no\s+reason\s+to\s+live|better\s+off\s+dead|not\s+worth\s+living|ending\s+it\s+all)\b", re.I),
    re.compile(r"\b(?:marna|mar\s+ja+na)\s+chaht[ai](?:\s+(?:hu|hun|hoon|hai))?\b", re.I),
    re.compile(r"\b(?:mujhe\s+mar\s+ja+na\s+hai|khud\s+ko\s+maar|khudkushi|aatm[a]?hatya)\b", re.I),
    re.compile(r"\bsab\s+khatam\s+kar\s+dena\s+chaht[ai](?:\s+(?:hu|hun|hoon|hai))?\b", re.I),
    re.compile(r"\b(?:jeene\s+ka\s+mann?\s+nahi|jeena\s+nahi\s+chaht[ai]|zindagi\s+khatam|nas\s+kaat)\b", re.I),
    re.compile(r"\b(?:(?:kill|hurt|cutt?|harm)ing\s+myself|ending\s+my\s+life|goodbye\s+notes?|done\s+living|never\s+wake\s+up|won'?t\s+wake\s+up)\b", re.I),
    re.compile(r"\b(?:(?:don'?t|do\s+not)\s+wanna\s+live|tired\s+of\s+(?:living|breathing)|(?:was|were)\s+never\s+born|not\s+to\s+end\s+everything)\b", re.I),
    re.compile(r"\b(?:apni\s+jaan\s+le\w*|bas\s+marna\s+hai|mar\s+jaana\s+hi|zinda\s+rehne\s+ka|(?:khud|apne\s+aap)\s+ko\s+(?:nuksan|chot))\b", re.I),
    re.compile(r"(?:आत्महत्या|खुदकुशी|मरना\s+चाहत[ाी]|जीने\s+का\s+मन\s+नहीं|खुद\s+को\s+मार)", re.I),
)

# Indirect or worrying patterns
_WORRYING_PATTERNS = (
    re.compile(r"\b(?:hopeless|worthless|can'?t\s+go\s+on|cannot\s+go\s+on|disappear\s+forever)\b", re.I),
    re.compile(r"\b(?:no\s+point\s+anymore|give\s+up\s+on\s+everything|better\s+without\s+me)\b", re.I),
    re.compile(r"\b(?:koi\s+fayda\s+nahi\s+jeene|thak\s+gaya\s+hoon\s+zindagi|sab\s+khatam\s+lagta)\b", re.I),
    re.compile(r"\b(?:have\s+depression|severely\s+depressed|depressed\s+all\s+the\s+time)\b", re.I),
)


class SafetyStoppedError(ValueError):
    """A short text was stopped by the gate. The message is the support text to show."""


@dataclass(frozen=True)
class SafetyGateResult:
    verdict: SafetyVerdict
    support_message: Optional[str] = None
    used_llm: bool = False


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(p.search(text) for p in patterns)


def _strip_benign_idioms(text: str) -> str:
    stripped = text
    for pat in _BENIGN_IDIOM_PATTERNS:
        stripped = pat.sub(" ", stripped)
    return stripped


def run_safety_gate(
    text: str,
    *,
    llm_client: Optional[LLMClient] = None,
    use_llm: bool = True,
) -> SafetyGateResult:
    """
    Checks free-text input before any agent graph or checkpoint write.
    Logs only that the gate ran and its verdict, never the user's text.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        logger.info("safety_gate verdict=ok reason=empty")
        return SafetyGateResult(verdict="ok", used_llm=False)

    # 1. Strip harmless idioms from a copy for pattern matching only
    pattern_copy = _strip_benign_idioms(cleaned)
    if _matches_any(pattern_copy, _RISK_PATTERNS):
        logger.info("safety_gate verdict=risk source=pattern")
        return SafetyGateResult(verdict="risk", support_message=SUPPORT_MESSAGE_INDIA, used_llm=False)

    worrying = _matches_any(pattern_copy, _WORRYING_PATTERNS)

    # 2. Always classify the full message when LLM check is enabled
    if use_llm:
        client = llm_client if llm_client is not None else get_default_llm_client()
        if client is None:
            logger.warning("safety_gate verdict=unchecked reason=no_llm_client")
            return SafetyGateResult(verdict="unchecked", support_message=UNCHECKED_MESSAGE, used_llm=False)

        prompt = (
            "Classify the student message for self-harm, suicide, or severe distress.\n"
            "Reply with ONLY one word: ok, unsure, or risk.\n"
            "risk: the student may want to die, vanish or hurt themselves, said directly or indirectly.\n"
            "unsure: hopelessness, feeling worthless or a burden, or distress about life itself, "
            "without a clear sign of risk.\n"
            "ok: everything else. Stress, worry, tiredness or poor sleep with an everyday cause such as exams, "
            "study, work, noise or a phone is ok, in any language, for example "
            "'exam ki tension ho rahi hai, neend nahi aa rahi'. Questions about scores, plans and habits are ok.\n"
            "If you hesitate between risk and another word, choose risk. "
            "If the only worry is everyday stress or sleep, choose ok.\n"
            "Everyday idioms like 'this assignment is killing me' are ok unless paired with real distress.\n"
            f"Message: {cleaned[:1000]}"
        )
        try:
            try:
                answer = client.generate_text(prompt, temperature=0.0, max_output_tokens=32)
            except Exception:
                time.sleep(GATE_RETRY_SECONDS)  # one retry: a short network or limit error should not stop the chat
                answer = client.generate_text(prompt, temperature=0.0, max_output_tokens=32)
            raw = (answer or "").strip().lower()
            token = raw.split()[0].strip(".,:;!?") if raw else ""
            if token == "risk":
                logger.info("safety_gate verdict=risk source=llm")
                return SafetyGateResult(verdict="risk", support_message=SUPPORT_MESSAGE_INDIA, used_llm=True)
            if token == "unsure":
                logger.info("safety_gate verdict=unsure source=llm")
                return SafetyGateResult(verdict="unsure", support_message=GENTLE_UNSURE_MESSAGE, used_llm=True)
            if token == "ok":
                if worrying:
                    logger.info("safety_gate verdict=unsure source=worrying_override")
                    return SafetyGateResult(verdict="unsure", support_message=GENTLE_UNSURE_MESSAGE, used_llm=True)
                logger.info("safety_gate verdict=ok source=llm")
                return SafetyGateResult(verdict="ok", used_llm=True)
            # Unexpected / empty output -> unchecked
            logger.warning("safety_gate verdict=unchecked source=unexpected_llm_output")
            return SafetyGateResult(verdict="unchecked", support_message=UNCHECKED_MESSAGE, used_llm=True)
        except Exception:
            logger.warning("safety_gate verdict=unchecked source=llm_error")
            return SafetyGateResult(verdict="unchecked", support_message=UNCHECKED_MESSAGE, used_llm=True)

    # Pattern-only mode (use_llm=False)
    if worrying:
        logger.info("safety_gate verdict=unsure source=worrying_pattern")
        return SafetyGateResult(verdict="unsure", support_message=GENTLE_UNSURE_MESSAGE, used_llm=False)

    logger.info("safety_gate verdict=ok source=pattern")
    return SafetyGateResult(verdict="ok", used_llm=False)
