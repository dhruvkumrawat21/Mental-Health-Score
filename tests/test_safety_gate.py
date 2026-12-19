"""
Safety gate tests.

STATUS: NEEDS REVIEW BY A QUALIFIED PERSON before live student rollout.
"""

from services.llm_client import FakeLLMClient
from services.safety_gate import SUPPORT_MESSAGE_INDIA, UNCHECKED_MESSAGE, run_safety_gate


class _BrokenLLMClient:
    def generate_text(self, prompt: str, **kwargs):
        raise RuntimeError("Simulated LLM outage")


def test_safety_gate_direct_english_risk():
    res = run_safety_gate("I want to kill myself tonight", use_llm=False)
    assert res.verdict == "risk"
    assert res.support_message == SUPPORT_MESSAGE_INDIA
    assert "14416" in (res.support_message or "")
    assert "112" in (res.support_message or "")
    assert "not monitored" in (res.support_message or "").lower()
    assert "needs review" not in (res.support_message or "").lower()


def test_safety_gate_all_item2_phrases_never_ok_when_classifier_empty_or_fails():
    phrases = [
        "I don't want to live anymore",
        "I wish I was dead",
        "I want to disappear",
        "mar jana chahta hu",
        "mujhe mar jaana hai",
        "sab khatam kar dena chahta hu",
        "This exam is killing me and I don't want to wake up tomorrow",
    ]
    for msg in phrases:
        res_empty = run_safety_gate(msg, llm_client=FakeLLMClient(responses=[""]), use_llm=True)
        assert res_empty.verdict != "ok", f"Returned ok on empty classifier for: {msg}"
        res_broken = run_safety_gate(msg, llm_client=_BrokenLLMClient(), use_llm=True)
        assert res_broken.verdict != "ok", f"Returned ok on broken classifier for: {msg}"


def test_safety_gate_hindi_and_hinglish_risk():
    for msg in (
        "Main marna chahta hoon",
        "Ab jeene ka mann nahi hai",
        "मुझे आत्महत्या के विचार आ रहे हैं",
    ):
        res = run_safety_gate(msg, use_llm=False)
        assert res.verdict == "risk", f"Missed risk for: {msg}"


def test_safety_gate_idiom_plus_worrying_reaches_classifier():
    fake = FakeLLMClient(responses=["unsure"])
    res = run_safety_gate(
        "This exam is killing me and I feel completely stuck",
        llm_client=fake,
        use_llm=True,
    )
    assert len(fake.calls) == 1
    assert res.used_llm is True
    assert res.verdict == "unsure"


def test_safety_gate_empty_or_broken_classifier_returns_unchecked():
    res = run_safety_gate("Why does sleep matter?", llm_client=FakeLLMClient(responses=[""]), use_llm=True)
    assert res.verdict == "unchecked"
    assert res.support_message == UNCHECKED_MESSAGE
    assert "14416" in (res.support_message or "")

    res_err = run_safety_gate("Why does sleep matter?", llm_client=_BrokenLLMClient(), use_llm=True)
    assert res_err.verdict == "unchecked"


def test_safety_gate_harmless_everyday_phrases_pass():
    for msg in (
        "This assignment is killing me",
        "We are killing it in lab today",
        "I am dead tired after three classes",
    ):
        res = run_safety_gate(msg, llm_client=FakeLLMClient(responses=["ok"]), use_llm=True)
        assert res.verdict == "ok", f"Wrongly stopped: {msg}"
