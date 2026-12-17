"""The composite-score cards: every card under bench/composites/ passes, and each refusal in the shared fixture is
worded exactly as the site's reader words it (web/test/composites.test.ts reads the same expected.json)."""

import json
from pathlib import Path

import pytest
import yaml

from selftrials_bench.composites import FACTS, check_all, check_card

ROOT = Path(__file__).resolve().parents[3]
TYPES = ROOT / "schema" / "types.yaml"
FIXTURE = ROOT / "web" / "test" / "fixtures" / "composites"
site = pytest.mark.skipif(not FIXTURE.is_dir(), reason="the site's shared fixture is not in the exported bench")


def test_every_card_in_the_bench_passes():
    assert check_all(ROOT / "bench", TYPES) == []
    assert len(list((ROOT / "bench" / "composites").glob("*.yaml"))) >= 20


@site
def test_refusals_match_the_sites_words():
    assert check_all(FIXTURE, TYPES) == json.loads((FIXTURE / "expected.json").read_text())


@site
def test_a_fact_without_a_source_is_refused():
    card = yaml.safe_load((FIXTURE / "composites" / "selftrials-recovery.yaml").read_text())
    types = set(yaml.safe_load(TYPES.read_text())["types"])
    tasks = {"hrv-night", "resting-hr-night"}
    assert check_card(card, "selftrials-recovery", types, tasks) == []
    card["transparency"]["weights"]["sources"] = []
    assert check_card(card, "selftrials-recovery", types, tasks) == ["transparency.weights has no source", "source buchheit-2014 is never cited"]


@site
def test_not_published_needs_the_date_it_was_checked():
    card = yaml.safe_load((FIXTURE / "composites" / "selftrials-recovery.yaml").read_text())
    types = set(yaml.safe_load(TYPES.read_text())["types"])
    del card["transparency"]["validation"]["checked"]
    reasons = check_card(card, "selftrials-recovery", types, {"hrv-night", "resting-hr-night"})
    assert reasons == ["transparency.validation is not published, so it needs the date it was checked"]


def test_oura_and_whoop_cards_say_they_come_from_public_pages():
    for p in (ROOT / "bench" / "composites").glob("*.yaml"):
        card = yaml.safe_load(p.read_text())
        assert list(card["transparency"]) == FACTS, p.name
        if card["maker"] in ("Oura", "WHOOP"):
            assert "public pages only" in card["terms"], p.name
