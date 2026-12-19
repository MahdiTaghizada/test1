import numpy as np
import pandas as pd
import pytest

TEMPLATES = {
    ("Debt collection", "I do not owe this debt"): "collector calls about a debt i do not owe agency harass",
    ("Mortgage", "FHA mortgage"): "mortgage servicer escrow payment foreclosure home loan modification",
    ("Credit card or prepaid card", "General-purpose credit card or charge card"):
        "credit card charge dispute interest statement limit",
    ("Credit card or prepaid card", "Gift card"): "prepaid gift card balance missing funds activation",
    ("Checking or savings account", "Checking account"): "checking account overdraft fee deposit branch",
    ("Student loan", "Federal student loan servicing"): "student loan servicer forgiveness repayment plan",
}


def make_cfpb_csv(path, n_per_year=60, seed=0):
    """A small CSV with the real CFPB column names, spanning 2016-2026, plus edge cases."""
    rng = np.random.default_rng(seed)
    rows, cid = [], 1000
    keys = list(TEMPLATES)
    for year in range(2016, 2027):
        for i in range(n_per_year):
            prod, sub = keys[i % len(keys)]
            words = TEMPLATES[(prod, sub)].split()
            text = " ".join(rng.choice(words, size=25)) + f" ref {cid}"
            rows.append({"Date received": f"{year}-{1 + i % 12:02d}-{1 + i % 28:02d}", "Product": prod,
                         "Sub-product": sub, "Issue": "Some issue", "Consumer complaint narrative": text,
                         "Complaint ID": str(cid), "State": "CA"})
            cid += 1
    # A 2020 complaint re-submitted in 2025 with different case/spacing: must be dropped from test.
    dup = "My bank charged me an OVERDRAFT fee  twice on XXXX/XXXX/2020 for one purchase."
    rows.append({"Date received": "2020-05-05", "Product": "Checking or savings account", "Sub-product": "",
                 "Issue": "x", "Consumer complaint narrative": dup, "Complaint ID": "1", "State": ""})
    rows.append({"Date received": "2025-05-05", "Product": "Checking or savings account", "Sub-product": "",
                 "Issue": "x", "Consumer complaint narrative": dup.lower().replace("  ", " "),
                 "Complaint ID": "2", "State": ""})
    # No narrative, too short, unmapped product: all dropped.
    rows.append({"Date received": "2021-01-01", "Product": "Mortgage", "Sub-product": "", "Issue": "x",
                 "Consumer complaint narrative": "", "Complaint ID": "3", "State": ""})
    rows.append({"Date received": "2021-01-01", "Product": "Mortgage", "Sub-product": "", "Issue": "x",
                 "Consumer complaint narrative": "too short", "Complaint ID": "4", "State": ""})
    rows.append({"Date received": "2021-01-01", "Product": "Other financial service", "Sub-product": "",
                 "Issue": "x", "Consumer complaint narrative": "a long enough text about some other service here",
                 "Complaint ID": "5", "State": ""})
    pd.DataFrame(rows).sample(frac=1, random_state=seed).to_csv(path, index=False)
    return path


@pytest.fixture
def cfpb_csv(tmp_path):
    return make_cfpb_csv(tmp_path / "complaints.csv")
