"""The 11 product teams and the mapping from CFPB product names to them.

The CFPB renamed and merged products over time (April 2017, 2022, 2024), so the raw
`Product` / `Sub-product` pair is mapped to one stable label. This keeps the train
(2017-2023), validation (2024) and test (2025-2026) splits on the same label set.
"""
from __future__ import annotations

LABELS: list[str] = [
    "credit_reporting",
    "debt_collection",
    "mortgage",
    "credit_card",
    "prepaid_card",
    "checking_savings",
    "student_loan",
    "vehicle_loan",
    "money_transfer",
    "personal_loan",
    "debt_management",
]

DISPLAY_NAMES: dict[str, str] = {
    "credit_reporting": "Credit reporting",
    "debt_collection": "Debt collection",
    "mortgage": "Mortgages",
    "credit_card": "Credit cards",
    "prepaid_card": "Prepaid cards",
    "checking_savings": "Checking & savings accounts",
    "student_loan": "Student loans",
    "vehicle_loan": "Vehicle loans & leases",
    "money_transfer": "Money transfers & virtual currency",
    "personal_loan": "Payday, title & personal loans",
    "debt_management": "Debt & credit management",
}

LABEL2ID: dict[str, int] = {name: i for i, name in enumerate(LABELS)}
ID2LABEL: dict[int, str] = dict(enumerate(LABELS))

# Lower-cased CFPB product name -> label. Products not listed here are dropped.
_PRODUCT_MAP: dict[str, str] = {
    "credit reporting, credit repair services, or other personal consumer reports": "credit_reporting",
    "credit reporting or other personal consumer reports": "credit_reporting",
    "credit reporting": "credit_reporting",
    "debt collection": "debt_collection",
    "mortgage": "mortgage",
    "credit card": "credit_card",
    "prepaid card": "prepaid_card",
    "checking or savings account": "checking_savings",
    "bank account or service": "checking_savings",
    "student loan": "student_loan",
    "vehicle loan or lease": "vehicle_loan",
    "money transfer, virtual currency, or money service": "money_transfer",
    "money transfers": "money_transfer",
    "virtual currency": "money_transfer",
    "payday loan, title loan, or personal loan": "personal_loan",
    "payday loan, title loan, personal loan, or advance loan": "personal_loan",
    "payday loan": "personal_loan",
    "debt or credit management": "debt_management",
}

# Sub-products of the merged "Credit card or prepaid card" product (2017-2022)
# that belong to the prepaid team.
_PREPAID_HINTS = ("prepaid", "gift card", "payroll card", "government benefit")


def map_product(product: object, sub_product: object = None) -> str | None:
    """Return the label for a CFPB product/sub-product pair, or None to drop the row."""
    if not isinstance(product, str):
        return None
    p = product.strip().lower()
    sp = sub_product.strip().lower() if isinstance(sub_product, str) else ""

    if p == "credit card or prepaid card":
        return "prepaid_card" if any(h in sp for h in _PREPAID_HINTS) else "credit_card"
    # Credit repair moved from credit reporting to "Debt or credit management" in 2024;
    # map the older complaints the same way so the label means one thing over time.
    if p.startswith("credit reporting") and sp == "credit repair services":
        return "debt_management"
    return _PRODUCT_MAP.get(p)
