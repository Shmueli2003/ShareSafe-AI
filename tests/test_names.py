"""Full names in free text, found by a Hebrew language model (masking/names.py)."""

import pytest

from sharesafe import config
from sharesafe.config import SCENARIOS
from sharesafe.masking import names
from sharesafe.masking.baseline import decide
from sharesafe.masking.names import find_full_names
from sharesafe.masking.split import split_details
from tests.test_split import line


def fake_model(*people, kind="PER", score=0.99):
    """Answers like the real model: every given word group it finds in the text, with its place."""
    def model(text):
        return [{"entity_group": kind, "start": text.index(p), "end": text.index(p) + len(p), "score": score}
                for p in people if p in text]
    return model


def found(text, model):
    return [(d.field_type, text[d.start:d.end]) for d in find_full_names(text, model)]


def test_a_full_name_inside_a_sentence_is_found():
    assert found("החבילה נמסרה לדנה כהן", fake_model("לדנה כהן")) == [("full_name", "לדנה כהן")]


def test_a_first_name_alone_is_not_a_full_name():
    # In customer service the greeting may show the first name.
    assert found("שלום דנה, יש עדכון", fake_model("דנה")) == []


def test_two_parts_side_by_side_are_one_name():
    # The model sometimes returns an initial and a surname as two people.
    assert found("קיבל: ר. אזולאי", fake_model("ר.", "אזולאי")) == [("full_name", "ר. אזולאי")]


def test_a_sure_word_carries_an_unsure_one_beside_it():
    def model(text):
        return [{"entity_group": "PER", "start": 6, "end": 10, "score": 1.0},
                {"entity_group": "PER", "start": 11, "end": 14, "score": 0.57}]
    assert found("נמסרה לשרה כהן בשעה 14:30", model) == [("full_name", "לשרה כהן")]


def test_places_and_unsure_answers_are_not_names():
    text = "השליח בדרך לבן גוריון 7, חיפה"
    assert found(text, fake_model("לבן גוריון", kind="FAC")) == []
    assert found(text, fake_model("לבן גוריון", score=0.5)) == []
    assert found(text, fake_model("לבן גוריון")) == []  # an address: the address route deals with it


def test_the_model_is_not_asked_about_text_that_cannot_hold_a_full_name():
    def never(text):
        raise AssertionError(text)
    for text in ("@dana.cohen84", "052-7654321", "wa.me/972527654321", "סטטוס", ""):
        assert find_full_names(text, never) == []


def test_without_the_model_nothing_is_found_and_nothing_breaks(monkeypatch):
    monkeypatch.setattr(config, "USE_NAME_MODEL", False)
    names.model.cache_clear()
    try:
        assert names.model() is None and find_full_names("נמסרה לדנה כהן") == []
    finally:
        names.model.cache_clear()


def test_a_status_with_a_name_is_cut_and_only_the_name_is_hidden():
    model = fake_model("לדנה כהן")
    starts = lambda text: [d.start for d in find_full_names(text, model)]  # noqa: E731
    regions = split_details([line("נמסרה לדנה כהן", label="סטטוס")], [starts])
    chosen = decide(regions, SCENARIOS["customer_service"], lambda text: find_full_names(text, model))
    assert [(r.text, kind) for r, kind, _ in chosen] == [("לדנה כהן", "full_name")]


# --- the real model ---------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    pytest.importorskip("transformers")
    if names.model() is None:
        pytest.skip("the name model is not on this computer: python -m sharesafe.masking.names --download")


@pytest.mark.parametrize("text,name", [
    ("נמסרה לדנה כהן", "לדנה כהן"),
    ("החבילה תימסר לנועה אברהם או לאחד מבני הבית", "לנועה אברהם"),
    ("איש קשר למסירה: יוסי מזרחי", "יוסי מזרחי"),
])
def test_the_real_model_finds_names_in_sentences(real, text, name):
    assert [text[d.start:d.end] for d in find_full_names(text)] == [name]


@pytest.mark.parametrize("text", [
    "שלום דנה", "תודה שקנית אצלנו! אלה פרטי ההזמנה שלך.", "השליח בדרך לבן גוריון 7, תל אביב-יפו",
    "העדכונים נשלחים לוואטסאפ שלך", "ממתינה לאיסוף תוך 3 ימי עסקים", "חנות הדוגמה",
])
def test_the_real_model_leaves_other_sentences_alone(real, text):
    assert find_full_names(text) == []
