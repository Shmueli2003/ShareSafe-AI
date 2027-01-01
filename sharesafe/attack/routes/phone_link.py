"""Route (c): a hidden phone number from a link that contains it (task #16).

People hide the phone in its row and forget that the same number is written
again inside a WhatsApp link ("wa.me/972527654321") or in its international form
("+972 52-765-4321"). The attacker only has to write it the local way: drop the
country code 972 and put back the leading 0 -> "052-7654321".

The route cannot know whose number it is. A shop's own WhatsApp link looks the
same, and then the guess is simply wrong (a control case).
"""

from __future__ import annotations

import re

from sharesafe.contracts import AttackerView, Guess

# 972, then the number without its leading 0: a mobile (5X) or 7X number has 2 + 7
# digits, a landline (2, 3, 4, 8, 9) has 1 + 7. A 0 that was kept after 972 is
# skipped. Spaces and hyphens may separate the parts, and the whole number must not
# be a piece of a longer one.
INTERNATIONAL = re.compile(r"(?<![0-9])972[-\s]?0?(5[0-9]|7[0-9]|[23489])[-\s]?([0-9]{3})[-\s]?([0-9]{4})(?![0-9])")


def phones_in(text: str) -> list[str]:
    """Every Israeli number written with the country code, as 05X-XXXXXXX, each once, in reading order."""
    found = [f"0{area}-{first}{last}" for area, first, last in INTERNATIONAL.findall(text)]
    return list(dict.fromkeys(found))


class PhoneLinkRoute:
    """For every mask that may hide a phone, guess it from every visible link or international number."""

    name = "phone_link"

    def run(self, view: AttackerView) -> list[Guess]:
        # Masks whose field is the phone, or unknown (no label: every route tries it).
        targets = [m for m in view.masks if m.field_type in (None, "phone")]
        candidates = [(t.id, phone) for t in view.texts for phone in phones_in(t.text)]
        return [Guess(target_mask_id=mask.id, target_type="phone", value=phone,
                      clue_ids=(clue_id,),  # hiding this one link defeats the guess
                      route=self.name)
                for mask in targets for clue_id, phone in candidates]
