"""Full names in free text, found by a Hebrew language model.

A label ("שם מלא:") tells where a name is only when there is one. In "החבילה נמסרה
לדנה כהן" there is no label, and no pattern describes a name, so a model that learned
Hebrew has to read the sentence. We use DictaBERT for named entities
(dicta-il/dictabert-ner, by DICTA, licence CC BY 4.0): a ready-made model, not trained
by us. It marks people, places, organisations and more; only people are used here.

It runs on this computer, without a network connection. Download it once:

    pip install -e .[names]
    python -m sharesafe.masking.names --download

Without it everything else works the same, and names in free text are not found.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from functools import lru_cache

from sharesafe import config
from sharesafe.attack.routes.address import addresses_in
from sharesafe.masking.recognizers import Detection

MODEL = "dicta-il/dictabert-ner"
SURE = 0.8      # the model's own confidence (0-1) in at least one word of a name
POSSIBLE = 0.5  # and in each of its other words
TWO_HEBREW_WORDS = re.compile(r"[א-ת][א-ת.'׳-]*\s+[א-ת]{2,}")


@lru_cache(maxsize=1)
def model() -> Callable[[str], list[dict]] | None:
    """The model, loaded once (a few seconds); None when it is turned off or not on this computer."""
    if not config.USE_NAME_MODEL:
        return None
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never look for updates on the internet
    try:
        from transformers import pipeline
        # "first": a word gets the answer of its first piece, so a name is never cut in the middle of a word.
        return pipeline("token-classification", model=MODEL, aggregation_strategy="first", device="cpu")
    except (ImportError, OSError) as e:
        logging.getLogger(__name__).warning("name model not available, names in free text are not found: %s",
                                            str(e).splitlines()[0])
        return None


def find_full_names(text: str, find: Callable[[str], list[dict]] | None = None) -> list[Detection]:
    """Every full name (at least two words) in one piece of visible text."""
    if not TWO_HEBREW_WORDS.search(text):
        return []  # no room for a full name: do not run the model
    find = find or model()
    if find is None:
        return []
    people: list[list] = []  # [start, end, best score]
    for e in find(text):
        if e["entity_group"] != "PER" or e["score"] < POSSIBLE:
            continue
        if people and not text[people[-1][1]:e["start"]].strip():
            people[-1][1:] = [e["end"], max(people[-1][2], e["score"])]  # the next word of the same name
        else:
            people.append([e["start"], e["end"], e["score"]])
    addresses = addresses_in(text)  # a street is often named after a person
    return [Detection("full_name", a, b) for a, b, score in people
            if score >= SURE and len(text[a:b].split()) >= 2 and not any(a < x.end and x.start < b for x in addresses)]


def name_starts(text: str) -> list[int]:
    return [d.start for d in find_full_names(text)]


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="The Hebrew name model.")
    parser.add_argument("--download", action="store_true", help="download the model once (about 700 MB)")
    parser.add_argument("text", nargs="*", help="find the full names in this text")
    args = parser.parse_args()
    if args.download:
        os.environ["HF_HUB_OFFLINE"] = "0"
    found = model()
    print("model:", MODEL if found else "not available")
    text = " ".join(args.text)
    if text:
        print([text[d.start:d.end] for d in find_full_names(text)])


if __name__ == "__main__":
    main()
