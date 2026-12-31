"""MOCK: one fixed Hebrew sentence per kind of extra mask (prototype card: "one fixed
explanation sentence per mask type").

Flag: config.USE_FIXED_EXPLANATIONS. Sentences written for each case are
semester B (task #26).
"""

from __future__ import annotations

from sharesafe import config

# Why a region was hidden, by the route of the guess it defeats.
EXPLANATIONS = {
    "id_check_digit": "הוסתר כי מהמספר הזה אפשר להשלים את מספר הזהות המוסתר בעזרת ספרת הביקורת.",
    "full_name": "הוסתר כי בעזרתו אפשר להרכיב את השם המלא המוסתר.",
    "phone_link": "הוסתר כי מספר הטלפון המוסתר כתוב גם בתוך הקישור הזה.",
    "address": "הוסתר כי הכתובת המוסתרת כתובה גם כאן.",
}

# Why a guess was NOT defeated: the only way would be to hide a needed field.
CONFLICT_EXPLANATION = "לא הוסתר: הדרך היחידה למנוע את השחזור היא להסתיר שדה שמטרת השיתוף צריכה."


def explanation_for(route: str) -> str:
    if not config.USE_FIXED_EXPLANATIONS:
        raise NotImplementedError("only the fixed explanation sentences exist (MOCK)")
    return EXPLANATIONS[route]


def conflict_explanation() -> str:
    if not config.USE_FIXED_EXPLANATIONS:
        raise NotImplementedError("only the fixed explanation sentences exist (MOCK)")
    return CONFLICT_EXPLANATION
