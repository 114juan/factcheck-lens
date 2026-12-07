"""Zero-dependency entity-conflict guard for claim deduplication and geographic filtering.

Why cosine similarity alone fails for news claim deduplication:
Embedding models frequently assign very high cosine similarity (~0.87-0.96) to
same-template claims about *different* subjects — for example:
  - "In Colombia voting is a right and not mandatory"
  - "In Chile voting is a right and not mandatory"

No single cosine threshold separates entity swaps from legitimate paraphrases.
This guard requires named-entity compatibility after vector retrieval: when both
claims name entities and share NONE in common, they refer to distinct subjects and
must not be deduplicated together.
"""

from __future__ import annotations

import re
import unicodedata

# Bilingual (EN/ES) geographic gazetteer: countries and common demonyms (accent-folded).
_GAZETTEER: set[str] = {
    # Countries (ES & EN)
    "colombia", "chile", "mexico", "argentina", "peru", "venezuela", "brasil", "brazil",
    "ecuador", "bolivia", "uruguay", "paraguay", "panama", "costa rica", "guatemala",
    "honduras", "nicaragua", "salvador", "el salvador", "cuba", "republica dominicana",
    "dominican republic", "espana", "spain", "estados unidos", "united states", "eeuu",
    "usa", "canada", "china", "rusia", "russia", "ucrania", "ukraine", "francia",
    "france", "alemania", "germany", "italia", "italy", "portugal", "reino unido",
    "united kingdom", "israel", "palestina", "palestine", "japon", "japan", "india",
    # Demonyms (ES & EN)
    "colombiano", "colombiana", "colombian",
    "chileno", "chilena", "chilean",
    "mexicano", "mexicana", "mexican",
    "argentino", "argentina", "argentinian",
    "peruano", "peruana", "peruvian",
    "venezolano", "venezolana", "venezuelan",
    "brasileno", "brasilena", "brazilian",
    "espanol", "espanola", "spanish",
    "american", "estadounidense",
    "ukrainian", "russian", "chinese", "french", "german",
}

# Function words (ES & EN) that often appear capitalized at the start of sentences.
_STOPWORDS: set[str] = {
    # Spanish
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a",
    "y", "o", "u", "e", "en", "con", "por", "para", "sin", "sobre", "tras", "entre",
    "desde", "hasta", "segun", "que", "quien", "como", "cuando", "donde", "porque",
    "si", "no", "es", "son", "fue", "fueron", "era", "ser", "esta", "este", "estos",
    "estas", "ese", "esa", "esos", "esas", "su", "sus", "le", "les", "lo", "se", "ya",
    "hay", "han", "ha", "haber", "muy", "mas", "pero", "tambien",
    # English
    "the", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "about", "into", "through", "during", "before", "after", "above",
    "below", "between", "under", "over", "this", "that", "these", "those", "is",
    "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "not", "all", "any",
    "some", "there", "their", "they", "them", "its", "who", "what", "when", "where",
    "why", "how", "according", "new",
}

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _fold(word: str) -> str:
    return _strip_accents(word).lower()


def gazetteer_entities(text: str) -> set[str]:
    """Extract normalized country/demonym references (case- and accent-insensitive).

    Unlike capitalized-word extraction, this signal is immune to article Title Case,
    making it safe for geographic prefiltering of news headlines and snippets.
    """
    entities: set[str] = set()
    folded = _fold(text or "")
    for term in _GAZETTEER:
        if re.search(rf"\b{re.escape(term)}\b", folded):
            entities.add(term)
    return entities


def _is_sentence_start(text: str, pos: int) -> bool:
    prefix = text[:pos].rstrip()
    return not prefix or prefix[-1] in ".!?\n"


def salient_entities(text: str) -> set[str]:
    """Extract normalized named entities (geographic gazetteer + non-stopword proper nouns).

    Sentence-initial capitalized words are ignored unless they appear in the geographic
    gazetteer or are uppercase acronyms (e.g., ``NASA``, ``WHO``), preventing ordinary
    sentence starters from causing false entity conflicts.
    """
    source = text or ""
    entities = gazetteer_entities(source)
    for match in _WORD_RE.finditer(source):
        word = match.group(0)
        folded = _fold(word)
        if folded in _STOPWORDS:
            continue
        is_acronym = len(word) >= 2 and word.isupper()
        if is_acronym:
            entities.add(folded)
            continue
        if word[:1].isupper() and len(word) >= 3 and not _is_sentence_start(source, match.start()):
            entities.add(folded)
    return entities


def claims_conflict(query_claim: str, candidate_claim: str) -> bool:
    """Return True when both claims name salient entities and share none in common.

    If either claim names no salient entities, returns False so generic paraphrases
    still match on semantic similarity.
    """
    query_entities = salient_entities(query_claim)
    candidate_entities = salient_entities(candidate_claim)
    if not query_entities or not candidate_entities:
        return False
    return query_entities.isdisjoint(candidate_entities)
