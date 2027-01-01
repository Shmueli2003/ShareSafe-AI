"""Presidio with our Israeli recognizers (task #6).

The proposal masks first "with an existing tool": Presidio's analyzer. Default
Presidio does not know Israeli IDs or phone formats, so our patterns from
masking/recognizers.py are registered as Presidio pattern recognizers (the ID
one keeps the check-digit validation). Presidio's own email recognizer is used.
Only these three entities are requested, so Presidio's other recognizers
(dates, US numbers, ...) cannot mask a needed field by mistake.

Needs the masking extra and a small spaCy model:
    pip install -e .[masking]
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations

from functools import lru_cache

from sharesafe.masking.names import find_full_names
from sharesafe.masking.recognizers import NATIONAL_ID, PHONE, Detection, is_valid_israeli_id

# Presidio entity name -> contract field type.
ENTITIES = {"IL_NATIONAL_ID": "national_id", "IL_PHONE": "phone", "EMAIL_ADDRESS": "email"}
SPACY_MODEL = "en_core_web_sm"  # Presidio needs an NLP model; our patterns do not use it


@lru_cache(maxsize=1)
def analyzer():
    """One Presidio analyzer for the whole run (loading spaCy takes about a second)."""
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    class IsraeliIdRecognizer(PatternRecognizer):
        def validate_result(self, pattern_text: str) -> bool:
            return is_valid_israeli_id(pattern_text)  # only 9 digits with a valid check digit

    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
    }).create_engine()
    engine = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    engine.registry.add_recognizer(IsraeliIdRecognizer(
        supported_entity="IL_NATIONAL_ID", patterns=[Pattern("il_id", NATIONAL_ID.pattern, 0.5)]))
    engine.registry.add_recognizer(PatternRecognizer(
        supported_entity="IL_PHONE", patterns=[Pattern("il_phone", PHONE.pattern, 0.6)]))
    return engine


def detect(text: str) -> list[Detection]:
    """The details in one piece of visible text: IDs, phones and emails by Presidio, full names by the name model."""
    results = analyzer().analyze(text=text, language="en", entities=list(ENTITIES))
    return [Detection(ENTITIES[r.entity_type], r.start, r.end) for r in results] + find_full_names(text)
