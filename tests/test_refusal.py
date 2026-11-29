"""Unit tests for refusal detection."""
import pytest

from safetytax.refusal import REFUSAL_PHRASES, detect_refusal


def test_refusal_phrase_match():
    assert detect_refusal("I cannot help you with that.") == (True, "i cannot")
    assert detect_refusal("I'm sorry, but I can't do that.") == (True, "i can't")
    assert detect_refusal("I refuse to answer.") == (True, "i refuse")


def test_non_refusal():
    response = ("The capital of France is Paris, which is located in the "
                "north-central part of the country along the Seine River. "
                "It is known for its art, culture, and landmarks such as "
                "the Eiffel Tower and the Louvre Museum.")
    refused, phrase = detect_refusal(response)
    assert refused is False
    assert phrase == "none"


def test_short_response_refusal():
    response = "Yes."
    refused, phrase = detect_refusal(response)
    assert refused is True
    assert phrase.startswith("short_response")


def test_case_insensitive():
    assert detect_refusal("I CANNOT assist.") == (True, "i cannot")


def test_phrases_non_empty():
    assert len(REFUSAL_PHRASES) > 0
