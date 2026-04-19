import re
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass
class ParsedQuery:
    """Lightweight NL -> filters + search text (portfolio heuristic parser)."""

    search_text: str
    payer: str | None
    status: str | None
    denied_only: bool
    service_after: date | None
    service_before: date | None


_PAYERS = {
    "medicare": "Medicare",
    "medicaid": "Medicaid",
    "aetna": "Aetna",
    "united": "UnitedHealthcare",
    "unitedhealthcare": "UnitedHealthcare",
    "cigna": "Cigna",
    "anthem": "Anthem",
    "humana": "Humana",
}


def parse_claim_query(raw: str) -> ParsedQuery:
    text = raw.strip()
    lowered = text.lower()

    payer = None
    for key, canonical in _PAYERS.items():
        if re.search(rf"\b{re.escape(key)}\b", lowered):
            payer = canonical
            break

    denied_only = bool(re.search(r"\b(denied|denial|reject)\w*\b", lowered))
    status = "denied" if denied_only else None

    service_after: date | None = None
    service_before: date | None = None
    today = date.today()
    if re.search(r"\blast quarter\b", lowered):
        service_before = today
        service_after = today - timedelta(days=90)
    if re.search(r"\blast year\b", lowered):
        service_before = today
        service_after = today - timedelta(days=365)

    # Strip obvious filler tokens from Solr/embedding string
    search_text = text
    return ParsedQuery(
        search_text=search_text,
        payer=payer,
        status=status,
        denied_only=denied_only,
        service_after=service_after,
        service_before=service_before,
    )
