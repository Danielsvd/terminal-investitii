"""Seriile FRED și BCE pe care Piață globală le cere la încărcarea implicită, pentru preîncărcarea în paralel
(data/prefetch.py). Fără `st.*`.

Lista NU e scrisă din memorie: e înregistrată din pagină (rularea smoke, 21.12.2026: 48 FRED + 7 BCE), iar smoke-ul
verifică la fiecare rulare că pagina nu cere nicio serie care lipsește de aici (altfel testul pică și lista se
completează). O pereche care nu se mai folosește doar consumă o cerere în plus; nu schimbă nicio valoare.
Perechea = exact argumentele funcției din app.py, pentru că ele formează cheia de cache:
- FRED: (cod, zile) pentru _fred_rate_series(cod, zile);
- BCE: (cheie, n_obs) pentru _ecb_rate_series(cheie, n_obs).
"""

GLOBAL_FRED = (
    ("ADPMNUSNERSA", 500),
    ("BAMLC0A0CM", 3700),
    ("BAMLH0A0HYM2", 3700),
    ("BAMLH0A0HYM2", 4400),
    ("CFNAIMA3", 4400),
    ("CFNAIMA3", 15000),
    ("CPIAUCSL", 500),
    ("CPIAUCSL", 900),
    ("CPILFESL", 500),
    ("DFEDTARL", 800),
    ("DFEDTARU", 800),
    ("DFF", 800),
    ("DFII10", 4400),
    ("DFII10", 7600),
    ("DGS10", 800),
    ("DGS10", 3700),
    ("DGS10", 4400),
    ("DGS10", 15000),
    ("DGS2", 800),
    ("DGS2", 4400),
    ("DGS3MO", 800),
    ("DGS3MO", 3700),
    ("DGS3MO", 4400),
    ("DGS3MO", 15000),
    ("DTWEXBGS", 4400),
    ("FEDFUNDS", 500),
    ("HOUST", 500),
    ("ICSA", 4400),
    ("INDPRO", 500),
    ("INDPRO", 4400),
    ("JTSJOL", 500),
    ("NFCI", 4400),
    ("PAYEMS", 500),
    ("PCEPILFE", 500),
    ("PCEPILFE", 4400),
    ("RRPONTSYD", 4400),
    ("RSAFS", 500),
    ("RSAFS", 4400),
    ("SAHMREALTIME", 500),
    ("SAHMREALTIME", 15000),
    ("T5YIFR", 4400),
    ("T5YIFR", 7600),
    ("UMCSENT", 500),
    ("UNRATE", 500),
    ("UNRATE", 4400),
    ("USREC", 15000),
    ("WALCL", 4400),
    ("WTREGEN", 4400),
)

# Cheile vechi ICP (set închis de BCE) nu se preîncarcă: se cer doar când seria HICP lipsește cu totul (22.12.2026).
GLOBAL_ECB = (
    ("FM/B.U2.EUR.4F.KR.DFR.LEV", 600),
    ("HICP/M.DE.N.000000.4D0.ANR", 30),
    ("HICP/M.RO.N.000000.4D0.ANR", 30),
    ("IRS/M.DE.L.L40.CI.0000.EUR.N.Z", 30),
    ("IRS/M.RO.L.L40.CI.0000.RON.N.Z", 30),
)
