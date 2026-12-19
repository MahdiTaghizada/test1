import pytest

from complaintrouter.labels import DISPLAY_NAMES, LABELS, map_product


def test_eleven_labels_with_names():
    assert len(LABELS) == 11 == len(set(LABELS))
    assert set(DISPLAY_NAMES) == set(LABELS)


@pytest.mark.parametrize("product,sub,expected", [
    ("Credit reporting, credit repair services, or other personal consumer reports", "Credit reporting",
     "credit_reporting"),
    ("Credit reporting or other personal consumer reports", "Credit reporting", "credit_reporting"),
    ("Credit reporting, credit repair services, or other personal consumer reports", "Credit repair services",
     "debt_management"),
    ("Debt or credit management", "Debt settlement", "debt_management"),
    ("Credit card or prepaid card", "General-purpose credit card or charge card", "credit_card"),
    ("Credit card or prepaid card", "Store credit card", "credit_card"),
    ("Credit card or prepaid card", "General-purpose prepaid card", "prepaid_card"),
    ("Credit card or prepaid card", "Gift card", "prepaid_card"),
    ("Credit card or prepaid card", "Payroll card", "prepaid_card"),
    ("Credit card", "Store credit card", "credit_card"),
    ("Prepaid card", "Gift card", "prepaid_card"),
    ("Checking or savings account", "Checking account", "checking_savings"),
    ("Payday loan, title loan, or personal loan", "Installment loan", "personal_loan"),
    ("Payday loan, title loan, personal loan, or advance loan", None, "personal_loan"),
    ("Money transfer, virtual currency, or money service", "Domestic (US) money transfer", "money_transfer"),
    ("  MORTGAGE ", "FHA mortgage", "mortgage"),
    ("Vehicle loan or lease", "Loan", "vehicle_loan"),
    ("Student loan", "Private student loan", "student_loan"),
    ("Debt collection", None, "debt_collection"),
])
def test_mapping(product, sub, expected):
    assert map_product(product, sub) == expected


@pytest.mark.parametrize("product", ["Other financial service", "Consumer Loan", "", None, float("nan")])
def test_unmapped_products_are_dropped(product):
    assert map_product(product, None) is None
