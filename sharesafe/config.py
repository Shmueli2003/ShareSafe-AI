"""Shared configuration (contract v0.2). Changing a value here is a contract change."""

from sharesafe.contracts import Scenario

SCENARIOS = {
    # Prototype scenario (CLAUDE.md section 3).
    "customer_service": Scenario(
        name="customer_service",
        protected=frozenset({"national_id", "full_name", "phone", "email", "address"}),
        needed=frozenset({"order_number", "date", "order_status"}),
    ),
    # "public_post" is semester B, task #26; its field lists are defined there.
}

# Every mask (baseline masking and repair) has this width, so a mask does not
# reveal the length of what it hides, nor which mask was added later.
# Placeholder: Yarin's agent proposes the real value in task #2, from the widest
# maskable field in the templates.
UNIFORM_MASK_WIDTH_PX = 200

# MOCK: the prototype builds the attacker view from the label file
# (sharesafe/evaluation/mock_view.py) instead of OCR + mask detection.
# Set to False once the OCR path (task #6) is used end to end.
# Not wired yet: the end-to-end run (task #9) reads this flag to choose the path.
USE_LABEL_VIEW = True
