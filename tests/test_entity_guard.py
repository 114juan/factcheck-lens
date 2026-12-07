"""Unit tests for the zero-dependency entity-conflict guard."""

from factcheck_lens.entity_guard import claims_conflict, gazetteer_entities, salient_entities


def test_gazetteer_detects_bilingual_countries_and_bigrams():
    assert gazetteer_entities("En Estados Unidos y Costa Rica subió el empleo") == {
        "estados unidos",
        "costa rica",
    }
    assert gazetteer_entities("Voting rules in Colombia vs Chile") == {"colombia", "chile"}


def test_claims_conflict_blocks_same_template_country_swaps():
    claim_co = "En Colombia el voto es un derecho y no es obligatorio"
    claim_cl = "En Chile el voto es un derecho y no es obligatorio"
    assert claims_conflict(claim_co, claim_cl) is True


def test_claims_conflict_allows_same_entity_paraphrases():
    claim_a = "El voto en Colombia no es obligatorio por ley"
    claim_b = "En Colombia votar es un derecho voluntario"
    assert claims_conflict(claim_a, claim_b) is False


def test_claims_conflict_allows_generic_claims_without_entities():
    assert claims_conflict("Drinking water improves focus", "Hydration boosts attention") is False


def test_salient_entities_skips_sentence_initial_stopwords():
    entities = salient_entities("According to Reuters, NASA launched Europa Clipper.")
    assert "reuters" in entities
    assert "nasa" in entities
    assert "according" not in entities
