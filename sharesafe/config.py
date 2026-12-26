"""Shared configuration (contract v0.2). Changing a value here is a contract change."""

from sharesafe.contracts import Scenario

SCENARIOS = {
    # Prototype scenario (prototype card).
    "customer_service": Scenario(
        name="customer_service",
        protected=frozenset({"national_id", "full_name", "phone", "email", "address"}),
        needed=frozenset({"order_number", "date", "order_status"}),
    ),
    # "public_post" is semester B, task #26; its field lists are defined there.
}

# Every mask (baseline masking and repair) has this width, so a mask does not
# reveal the length of what it hides, nor which mask was added later.
# Set in task #2: the widest field that can be hidden in the order template is
# the email, at most 273px (measured over every name, street and city in
# generator/fake_data.py), plus a margin. The generator refuses to write an
# image with a hideable field wider than this.
UNIFORM_MASK_WIDTH_PX = 300

# MOCK: the prototype builds the attacker view from the label file
# (sharesafe/evaluation/mock_view.py) instead of OCR + mask detection.
# Set to False once the OCR path (task #6) is used end to end.
# Not wired yet: the end-to-end run (task #9) reads this flag to choose the path.
USE_LABEL_VIEW = True

# MOCK: route (b) uses a small hand-written surname transliteration table
# (sharesafe/attack/routes/name_tables.py), as the prototype card allows.
# Set to False once a real name-frequency list replaces it; until then,
# False makes route (b) stop with a clear error instead of using the mock.
USE_SMALL_NAME_TABLES = True

# MOCK: every extra mask gets one fixed Hebrew sentence per route
# (sharesafe/repair/explain.py), as the prototype card says. Set to False once
# sentences written for each case replace them (task #26); until then, False
# makes the repair stop with a clear error instead of using the mock.
USE_FIXED_EXPLANATIONS = True
