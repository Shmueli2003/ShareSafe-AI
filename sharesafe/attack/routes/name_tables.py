"""MOCK: small hand-written surname transliteration table (prototype card: "the
transliteration table and the name list are small and written by hand").

Flag: config.USE_SMALL_NAME_TABLES. A full version would rank spellings by a
real name-frequency list instead of this hand ranking.

This is public knowledge the attacker may use: common Israeli surnames, their
Latin spellings (as in usernames and emails) and their Hebrew spellings.
Each Latin key maps to its Hebrew spellings, the most common one first (a hand
ranking, not measured frequencies).
"""

SURNAME_SPELLINGS: dict[str, tuple[str, ...]] = {
    "cohen": ("כהן", "כוהן", "קוהן"),
    "kohen": ("כהן", "כוהן"),
    "levi": ("לוי",),
    "levy": ("לוי",),
    "mizrahi": ("מזרחי",),
    "peretz": ("פרץ",),
    "perez": ("פרץ",),
    "biton": ("ביטון",),
    "dahan": ("דהן",),
    "avraham": ("אברהם",),
    "friedman": ("פרידמן", "פרידמאן"),
    "azulay": ("אזולאי",),
    "azulai": ("אזולאי",),
    "shapira": ("שפירא", "שפירו"),
    "shapiro": ("שפירו", "שפירא"),
    "gabay": ("גבאי",),
    "gabai": ("גבאי",),
    "ohayon": ("אוחיון",),
    "katz": ("כץ",),
}

# First names in usernames, Latin -> the usual Hebrew spelling. The same kind of
# MOCK as above: common names, written by hand.
FIRST_NAME_SPELLINGS: dict[str, str] = {
    "dana": "דנה", "noa": "נועה", "michal": "מיכל", "yael": "יעל", "tamar": "תמר", "shira": "שירה",
    "maya": "מאיה", "rotem": "רותם", "ori": "אורי", "yossi": "יוסי", "daniel": "דניאל", "itay": "איתי",
    "omer": "עומר", "ron": "רון", "noam": "נועם", "ido": "עידו", "sarah": "שרה", "rachel": "רחל",
    "moshe": "משה", "david": "דוד", "yosef": "יוסף", "avi": "אבי", "gal": "גל", "tal": "טל",
    "lior": "ליאור", "eyal": "אייל", "adi": "עדי", "hila": "הילה", "ronit": "רונית", "amit": "עמית",
}
