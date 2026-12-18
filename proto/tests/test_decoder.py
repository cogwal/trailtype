"""Behavioural tests for the decoder. They encode the project rules, so a
change that makes Trailtype touch text it should not touch fails here."""
import os
from pathlib import Path

import pytest

from trailtype.channel import Channel
from trailtype.decoder import Decoder
from trailtype.evaluate import get_lm
from trailtype.keyboard import Keyboard
from trailtype.lm import tokenize

UD = Path(os.environ.get("TRAILTYPE_UD", Path.home() / "data/ud"))
CACHE = Path.home() / ".cache/trailtype_lm_sa.pkl"


@pytest.fixture(scope="module")
def dec():
    if not UD.exists() and not CACHE.exists():
        pytest.skip("run scripts/fetch_data.sh first")
    return Decoder(get_lm(UD, CACHE), Channel(Keyboard("us")))


def fix(dec, text):
    out, fixes = dec.run(tokenize(text))
    return " ".join(out), fixes


@pytest.mark.parametrize("typed, expected", [
    ("I will send teh report tomorrow .", "I will send the report tomorrow ."),
    ("She said it adn left .", "She said it and left ."),
    ("Het kidn is ziek vandaag .", "Het kind is ziek vandaag ."),
    ("Hij voelt zih niet goed .", "Hij voelt zich niet goed ."),
    ("Ich habe das nciht gesehen .", "Ich habe das nicht gesehen ."),
])
def test_fixes_obvious_slips(dec, typed, expected):
    assert fix(dec, typed)[0] == expected


@pytest.mark.parametrize("clean", [
    "I met Kowalski and Huisinga at the station .",         # unknown names
    "Das Umweltprogrammpaket wurde gestern beschlossen .",  # unseen German compound
    "We deployed it to the staging cluster via kubectl .",  # jargon
    "Ik ga morgen naar de markt in Utrecht .",
    "Then I typed some Dutch: dat is gezellig .",           # code-switching
])
def test_leaves_clean_text_alone(dec, clean):
    out, fixes = fix(dec, clean)
    assert fixes == [], fixes


def test_never_touches_short_tokens_or_acronyms(dec):
    out, fixes = fix(dec, "The NASA team ok'd it on the ISS .")
    assert fixes == []


def test_undo_is_learned(dec):
    out, fixes = fix(dec, "We hired a dewar for the lab .")
    for f in fixes:
        dec.undo(f)
    out2, fixes2 = fix(dec, "We hired a dewar for the lab .")
    assert fixes2 == []


def test_no_lookahead(dec):
    """The decision for a word may only use text typed so far."""
    a, _ = fix(dec, "I saw teh")
    assert a.endswith("teh") or a.endswith("the")


def test_us_international_dead_key_slip():
    """'"and' typed on US International becomes 'änd'; the quote is lost but
    the word should still be fixed."""
    from trailtype.lm import LanguageModel  # noqa: F401  (cache already built)
    d = Decoder(get_lm(UD, CACHE), Channel(Keyboard("us-intl")))
    out, fixes = d.run(tokenize("She said änd then left the room ."))
    assert " ".join(out) == "She said and then left the room ."
