"""Test de fum: rulează toată aplicația cu date simulate și raportează excepțiile.

Nu atinge rețeaua și nu are nevoie de chei: yfinance, FRED, RSS și Google Sheets
sunt înlocuite cu date sintetice, iar modelele grele (Prophet, FinBERT) cu
substitute. Verifică un singur lucru: că fiecare secțiune se execută până la
capăt, inclusiv pe simboluri cu date lipsă (None), ca la BVB și la ETF-uri.
NU verifică dacă cifrele reale de la Yahoo sunt corecte.

Rulare, din rădăcina repo-ului:
    pip install -r requirements.txt pytest      # torch, transformers și prophet nu sunt necesare aici
    python tests/smoke/run_smoke.py

Cod de ieșire 0 = nicio excepție și niciun mesaj de eroare neașteptat.
"""
import os
import re
import sys
import time
import types
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
APP_DIR = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else ROOT
os.chdir(APP_DIR)
sys.path.insert(0, APP_DIR)
from data import fred_calendar as fred_cal   # noqa: E402  (deciziile FOMC din calendarul Fed)

TODAY = pd.Timestamp.today().normalize()
NO_DATA = {"NODATA.RO", "NODATA", "BVBONLY"}   # simboluri fără nicio cotație (BVBONLY.RO are: rezolvarea .RO din Watchlist)
NEW_LISTING = {"NEWCO"}            # simbol listat de 60 de ședințe


# --------------------------------------------------------------------------
# Date sintetice
# --------------------------------------------------------------------------
def _seed(sym):
    return sum(ord(c) * (i + 1) for i, c in enumerate(sym)) % (2**31)


def _ohlcv(sym, n, tz=None):
    """Mers aleator determinist, cu o corecție de 25% la mijloc (ca stopul ATR să fie atins)."""
    idx = pd.bdate_range(end=TODAY, periods=n, tz=tz)
    if sym in NO_DATA:
        return pd.DataFrame(np.nan, index=idx, columns=["Open", "High", "Low", "Close", "Volume"])
    rng = np.random.default_rng(_seed(sym))
    rets = rng.normal(0.0004, 0.015, n)
    if n > 200:
        rets[n // 2: n // 2 + 10] = -0.03
    close = (20 + _seed(sym) % 300) * np.exp(np.cumsum(rets))
    df = pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.003, n)),
        "High": close * 1.012,
        "Low": close * 0.988,
        "Close": close,
        "Volume": rng.integers(50_000, 5_000_000, n).astype(float),
    }, index=idx)
    if sym in NEW_LISTING:
        df.iloc[:-60] = np.nan
    return df


def _n_rows(period=None, start=None):
    if start is not None:
        return max(len(pd.bdate_range(pd.Timestamp(start).tz_localize(None), TODAY)), 2)
    return {"1d": 1, "5d": 5, "1mo": 22, "3mo": 64, "6mo": 127, "1y": 252, "2y": 504, "3y": 756, "5y": 1260, "11y": 2772}.get(period, 252)


RICH_INFO = dict(
    longName="Compania Test SA", sector="Technology", industry="Software", currency="USD",
    marketCap=2.5e12, trailingPE=28.0, forwardPE=25.0, priceToBook=9.0, trailingEps=6.1, bookValue=4.2,
    returnOnEquity=0.35, returnOnAssets=0.18, profitMargins=0.24, operatingMargins=0.30,
    debtToEquity=140.0, currentRatio=1.1, quickRatio=0.9, beta=1.2, payoutRatio=0.15, dividendRate=0.96,
    totalRevenue=3.8e11, netIncomeToCommon=9.7e10, totalCash=6e10, totalDebt=1.1e11,
    operatingCashflow=1.1e11, currentPrice=180.0, previousClose=178.5,
    recommendationKey="buy", recommendationMean=1.9, targetMeanPrice=210.0,
    heldPercentInstitutions=0.61, fullTimeEmployees=150000, city="Cupertino", country="US",
    website="https://example.com", longBusinessSummary="Descriere de test. " * 60,
    companyOfficers=[{"name": "Ion Popescu", "title": "CEO & Director"}],
)
# Ca la BVB / ETF-uri: cheile există, dar multe au valoarea None
SPARSE_INFO = dict(
    longName=None, sector=None, industry=None, currency="RON",
    marketCap=None, trailingPE=None, forwardPE=None, priceToBook=None, trailingEps=None, bookValue=None,
    returnOnEquity=None, returnOnAssets=None, profitMargins=None, operatingMargins=None,
    debtToEquity=None, currentRatio=None, quickRatio=None, beta=None, payoutRatio=None, dividendRate=None,
    totalRevenue=None, netIncomeToCommon=None, totalCash=None, totalDebt=None, operatingCashflow=None,
    currentPrice=None, previousClose=None, recommendationKey=None, recommendationMean=None,
    targetMeanPrice=None, heldPercentInstitutions=None, fullTimeEmployees=None, city=None, country=None,
    website=None, longBusinessSummary=None, companyOfficers=None,
)
# Companie cu pierderi: profit net negativ, EPS negativ
LOSS_INFO = dict(RICH_INFO, longName="Pierderi Corp", sector="Financial Services", trailingEps=-1.2,
                 trailingPE=None, netIncomeToCommon=-5e8, profitMargins=-0.12, returnOnEquity=-0.2,
                 debtToEquity=900.0, payoutRatio=None, dividendRate=None)


# contractul activ din spatele simbolului continuu; NG=F lipsește intenționat (variația zilei → N/A)
FUTURE_CONTRACTS = {"GC=F": "GCG27.CMX", "SI=F": "SIH27.CMX", "CL=F": "CLG27.NYM", "BZ=F": "BZH27.NYM", "HG=F": "HGH27.CMX"}


def _info_for(sym):
    if sym in FUTURE_CONTRACTS:
        return {"underlyingSymbol": FUTURE_CONTRACTS[sym]}
    if sym == "NG=F":
        return {}
    if sym == "EMPTY":   # ca pe Streamlit Cloud când Yahoo refuză endpoint-ul de fundamentale
        return {"trailingPegRatio": None}
    if sym.endswith(".RO") or sym.endswith(".DE"):
        return dict(SPARSE_INFO)
    if sym == "LOSS":
        return dict(LOSS_INFO)
    if sym == "FONDETF":
        return dict(RICH_INFO, quoteType="ETF")
    if sym.endswith(".PA"):   # companie din zona euro cu date complete: AAA în EUR = proxy
        return dict(RICH_INFO, currency="EUR", financialCurrency="EUR")
    return dict(RICH_INFO)


class _FastInfo:
    def __init__(self, sym):
        df = _ohlcv(sym, 5)
        self.last_price = float(df["Close"].iloc[-1]) if df["Close"].notna().any() else None
        self.previous_close = float(df["Close"].iloc[-2]) if df["Close"].notna().any() else None
        self.currency = "RON" if sym.endswith(".RO") else ("EUR" if sym.endswith((".DE", ".PA")) else "USD")
        if sym.endswith(".L"):   # Londra: acțiunile în pence; ETC-ul pe aur EGLN.L într-o linie în EUR (ca pe test1, 09.11)
            self.currency = "EUR" if sym == "EGLN.L" else "GBp"
        self.market_cap = 1e9


class FakeTicker:
    def __init__(self, sym, *a, **k):
        self.ticker = sym

    @property
    def splits(self):                       # cardul „Creștere” (SEC): fără split-uri în datele false
        return pd.Series(dtype=float)

    def history(self, period="1mo", **k):
        if self.ticker in NO_DATA or self.ticker == "INVALID":
            return pd.DataFrame()
        df = _ohlcv(self.ticker, _n_rows(period), tz="America/New_York").dropna(how="all")
        if self.ticker == "^TNX":      # randament în procente, ca la Yahoo (4,2 = 4,2%)
            df = df.assign(Close=4.2)
        if self.ticker == "^IRX":      # titluri SUA 3 luni, în procente
            df = df.assign(Close=3.9)
        if k.get("auto_adjust") is False and k.get("actions"):   # cardul „Creștere”: preț ajustat + dividende
            ix = df.index.tz_localize(None).to_series()
            q = (ix.dt.month.isin([3, 6, 9, 12]) & ~ix.dt.to_period("M").duplicated()).to_numpy()
            df = df.assign(Dividends=np.where(q, 0.25, 0.0))
            df["Adj Close"] = df["Close"] * (1.01 ** (np.arange(len(df)) / 252))   # ~1%/an din dividende reinvestite
        df.index.name = "Date"
        return df

    @property
    def info(self):
        return _info_for(self.ticker)

    @property
    def fast_info(self):
        return _FastInfo(self.ticker)

    def get_earnings_dates(self, limit=12):
        # Idei și strategii: ultimul anunț acum 20 de zile (surpriză +5%), următorul peste 6 zile (steag „rezultate”).
        if self.ticker.endswith(".RO"):
            return None
        idx = pd.DatetimeIndex([TODAY + pd.Timedelta(days=6), TODAY - pd.Timedelta(days=20),
                                TODAY - pd.Timedelta(days=111)]).tz_localize("America/New_York")
        return pd.DataFrame({"EPS Estimate": [1.2, 1.0, 0.9], "Reported EPS": [np.nan, 1.05, 0.95],
                             "Surprise(%)": [np.nan, 5.0, 5.6]}, index=idx)

    @property
    def eps_trend(self):
        if self.ticker.endswith(".RO"):
            return None
        return pd.DataFrame({"current": [1.1, 1.2, 4.6, 5.1], "7daysAgo": [1.1, 1.2, 4.6, 5.1],
                             "30daysAgo": [1.08, 1.18, 4.55, 5.0], "60daysAgo": [1.06, 1.15, 4.5, 4.95],
                             "90daysAgo": [1.05, 1.1, 4.4, 4.9]}, index=["0q", "+1q", "0y", "+1y"])

    @property
    def earnings_history(self):
        if self.ticker.endswith(".RO"):
            return None
        return pd.DataFrame({"epsEstimate": [1.0, 1.1], "epsActual": [1.05, 1.0],
                             "epsDifference": [0.05, -0.1], "surprisePercent": [0.05, -0.09]},
                            index=pd.to_datetime(["2025-12-31", "2026-03-31"]))

    def _fin(self, freq, n):
        cols = pd.date_range(end=TODAY, periods=n, freq=freq)[::-1]
        if self.ticker.endswith(".RO"):
            return pd.DataFrame()
        return pd.DataFrame([[1e9 * (i + 5) for i in range(n)], [1e8 * (i - 1) for i in range(n)],
                             [1.55e10] * n, [3.5e9] * n, [1.8e10] * n, [1.15e11] * n, [3e8 * (i + 5) for i in range(n)],
                             [4e8 * (i + 5) for i in range(n)], [3.6e8 * (i + 5) for i in range(n)]],
                            index=["Total Revenue", "Net Income", "Diluted Average Shares",
                                   "Interest Expense", "Tax Provision", "Pretax Income", "EBIT", "Gross Profit", "EBITDA"], columns=cols)

    def _stmt(self, freq, n, rows):
        """Bilanț / flux de numerar sintetic. .RO: gol (ca la Yahoo). NEWCO: capex peste CFO (FCF negativ)."""
        if self.ticker.endswith(".RO"):
            return pd.DataFrame()
        cols = pd.date_range(end=TODAY, periods=n, freq=freq)[::-1]
        scale = 0.25 if n == 5 else 1.0     # trimestrele sunt un sfert din an
        data = {name: [value * (scale if flow else 1.0) * (1 - 0.05 * i) for i in range(n)]
                for name, (value, flow) in rows.items()}
        return pd.DataFrame(data, index=cols).T

    _BALANCE = {"Total Debt": (1.1e11, False), "Cash Cash Equivalents And Short Term Investments": (6e10, False),
                "Ordinary Shares Number": (1.5e10, False), "Total Assets": (3.6e11, False),
                "Stockholders Equity": (7e10, False), "Current Assets": (1.4e11, False),
                "Current Liabilities": (1.3e11, False), "Inventory": (7e9, False),
                "Retained Earnings": (2e10, False), "Total Liabilities Net Minority Interest": (2.9e11, False),
                "Long Term Debt": (9e10, False)}

    def _cash_rows(self):
        capex = -3e11 if self.ticker == "NEWCO" else -1.0e10
        return {"Operating Cash Flow": (1.1e11, True), "Capital Expenditure": (capex, True)}

    @property
    def balance_sheet(self):
        return self._stmt(pd.offsets.YearEnd(), 4, self._BALANCE)

    @property
    def quarterly_balance_sheet(self):
        return self._stmt(pd.offsets.QuarterEnd(), 5, self._BALANCE)

    @property
    def cashflow(self):
        return self._stmt(pd.offsets.YearEnd(), 4, self._cash_rows())

    @property
    def quarterly_cashflow(self):
        return self._stmt(pd.offsets.QuarterEnd(), 5, self._cash_rows())

    @property
    def financials(self):
        return self._fin(pd.offsets.YearEnd(), 4)

    @property
    def quarterly_financials(self):
        return self._fin(pd.offsets.QuarterEnd(), 5)

    @property
    def options(self):
        if "." in self.ticker or self.ticker == "EMPTY":
            return ()
        return tuple((TODAY + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (3, 31, 59))

    def option_chain(self, exp):
        spot = _FastInfo(self.ticker).last_price
        strikes = np.round(spot * np.linspace(0.8, 1.2, 17), 0)
        rng = np.random.default_rng(_seed(self.ticker))

        def side():
            return pd.DataFrame({"strike": strikes,
                                 "openInterest": rng.integers(0, 5000, len(strikes)).astype(float),
                                 "volume": rng.integers(0, 2000, len(strikes)).astype(float),
                                 "impliedVolatility": rng.uniform(0.15, 0.6, len(strikes)),
                                 "bid": np.full(len(strikes), 1.0)})
        calls, puts = side(), side()
        calls.loc[0, "openInterest"] = np.nan   # Yahoo trimite uneori NaN
        return types.SimpleNamespace(calls=calls, puts=puts)

    @property
    def major_holders(self):
        if self.ticker.endswith(".RO") or self.ticker == "EMPTY":
            return pd.DataFrame()
        # Formatul yfinance 1.x, inclusiv rândurile care NU sunt deținerea totală (număr, free float)
        return pd.DataFrame({"Value": [0.021, 0.61, 0.63, 3500.0]},
                            index=["insidersPercentHeld", "institutionsPercentHeld",
                                   "institutionsFloatPercentHeld", "institutionsCount"])

    @property
    def institutional_holders(self):
        if self.ticker.endswith(".RO"):
            return None
        return pd.DataFrame({"Holder": ["Fond A", "Fond B"], "pctHeld": [0.08, 0.07], "Value": [2e11, 1.7e11]})


def fake_download(tickers, period=None, start=None, group_by="column", **k):
    """Imită forma din yfinance 1.x: MultiIndex mereu, (câmp, simbol) sau (simbol, câmp)."""
    if isinstance(tickers, str):
        tickers = tickers.split()
    n = _n_rows(period, start)
    frames = {t: _ohlcv(t, n) for t in tickers}
    if "^STOXX" in tickers and len(tickers) > 60:
        # ca pe test1 la 05.11: în cererea mare a Europei Yahoo refuză cele mai multe simboluri (coloane goale);
        # recererea în grupuri mici (app._download_briefing) trebuie să le completeze
        for i, t in enumerate(tickers):
            if i % 8:
                frames[t] = frames[t] * np.nan
    if group_by == "ticker":
        out = pd.concat(frames, axis=1)
    else:
        out = pd.concat(frames, axis=1).swaplevel(axis=1).sort_index(axis=1)
    out.index.name = "Date"
    return out


def expected_pilon2_tlv():
    """Deținerea și Δ TLV din foaia falsă, recalculate cu fake_download ca în app.pilon2_holdings (calcul independent
    de interfață: aceleași funcții pure, aceeași cerere de prețuri)."""
    from analytics import pilon2 as p2x
    from data.helpers import close_frame as cf, ro_spec as rs
    from data.pilon2 import parse_holdings
    hdf, _ = parse_holdings(SHEETS["Pilon2_detineri"])
    bvb = hdf[hdf["Symbol"].fillna("").str.endswith(".RO")]
    syms = sorted(bvb["Symbol"].unique())
    start = (bvb["Date"].min() - pd.Timedelta(days=p2x.MAX_PRICE_LAG_DAYS + 3)).strftime("%Y-%m-%d")
    reb, _kept = p2x.rebase_quantities(hdf, cf(fake_download(syms, start=start), syms))
    tot = p2x.totals(p2x.company_panel(p2x.build_panel(reb), "TLV.RO"))
    last = tot[tot["Date"] == p2x.reference_date(p2x.company_panel(p2x.build_panel(reb), "TLV.RO"))].iloc[-1]
    return f"{rs(',.0f')(last['Acțiuni'])} acț.", f"{rs('+,.0f')(last['dQ'])} acț."


class FakeTickers:
    def __init__(self, symbols, *a, **k):
        if isinstance(symbols, str):
            symbols = symbols.split()
        self.tickers = {s: FakeTicker(s) for s in symbols}


FRED_DAILY = {"DFEDTARL": 4.25, "DFEDTARU": 4.50, "DFF": 4.33, "DGS3MO": 4.20, "DGS2": 3.90, "DGS10": 4.40, "BAMLH0A0HYM2": 3.10, "BAMLC0A0CM": 0.85,
             "DFII10": 1.90, "T5YIFR": 2.25, "DTWEXBGS": 121.0, "RRPONTSYD": 0.7, "BAA10Y": 1.80,
             "DCOILBRENTEU": 78.0, "T5YIE": 2.30}


def fake_fred(code, source, start, end):
    if code in FRED_DAILY:                      # randamente zilnice (dobânzi comparate), ușor crescătoare
        didx = pd.bdate_range(end=TODAY, periods=560)
        return pd.DataFrame({code: [FRED_DAILY[code] + 0.001 * i for i in range(len(didx))]}, index=didx)
    idx = pd.date_range(end=TODAY - pd.offsets.MonthBegin(2), periods=16, freq="MS")
    base = {"CPIAUCSL": 320.0, "CPILFESL": 325.0, "PCEPILFE": 125.0, "UNRATE": 4.2, "FEDFUNDS": 4.3,
            "PAYEMS": 159000.0, "ADPMNUSNERSA": 132971000.0, "JTSJOL": 7400.0, "RSAFS": 720000.0,
            "INDPRO": 103.0, "HOUST": 1350.0, "UMCSENT": 62.0, "IRLTLT01DEM156N": 3.1, "AAA": 5.4, "GS10": 4.5, "CFNAIMA3": 0.25,
            "SAHMREALTIME": 0.20, "USREC": 0.0, "ICSA": 225000.0, "NFCI": -0.45,
            "ANFCI": -0.30, "NFCIRISK": -0.35, "NFCICREDIT": -0.20, "NFCILEVERAGE": -0.10,
            "WALCL": 6737773.0, "WTREGEN": 962700.0}[code]
    step = 0.0025 if code not in ("UNRATE", "FEDFUNDS", "IRLTLT01DEM156N", "AAA", "GS10", "CFNAIMA3", "SAHMREALTIME", "USREC", "NFCI") else 0.0
    return pd.DataFrame({code: [base * (1 + step) ** i for i in range(len(idx))]}, index=idx)


def _xa_aligned(at, required_cols):
    """Tabelul din blocul Legături care are coloanele `required_cols`: eticheta la stânga, toate celelalte coloane centrate."""
    import json as _json
    for d in at.dataframe:
        df_ = getattr(d.value, "data", d.value)
        cols = list(getattr(df_, "columns", []))
        if set(required_cols) <= set(cols):
            cfg = _json.loads(d.proto.columns or "{}")
            label = cols[0]
            assert cfg.get(label, {}).get("alignment") == "left", (label, cfg)
            bad = [c for c in cols[1:] if cfg.get(c, {}).get("alignment") != "center"]
            assert not bad, f"coloane nealiniate: {bad}"
            return True
    raise AssertionError(f"lipsește tabelul cu {required_cols}")


def fake_feed(url):
    # Pe fluxul unui simbol, știrile pare îl menționează (rămân după filtrul pe emitent), cele impare nu.
    sym = url.split("s=", 1)[1].split("&", 1)[0].split(".")[0] if "s=" in url else ""

    def entry(i):
        ts = time.gmtime(time.time() - i * 3600)
        about = f"{sym} " if sym and i % 2 == 0 else ""
        return types.SimpleNamespace(
            title=f"Știre <b>test</b> {i}: {about}banca centrală și tehnologia AI", link="https://example.com/a",
            summary="<p>Rezumat cu <a href='x'>HTML</a> netăiat corect " + "text " * 80,
            published_parsed=ts, updated_parsed=ts, published="x")
    feed = types.SimpleNamespace(get=lambda k, d=None: "Ziarul Financiar Test" if k == "title" else d)
    entries = [entry(i) for i in range(6)]
    if "s=NVDA," in url:     # Radar evenimente: un eveniment cu beneficiari (fluxul Yahoo pe grupul NVDA, MSFT...)
        ts = time.gmtime(time.time() - 2 * 3600)
        entries.append(types.SimpleNamespace(title="Nvidia faces espionage probe; shares fall", link="https://example.com/n",
                                             summary="", published_parsed=ts, updated_parsed=ts, published="x"))
    return types.SimpleNamespace(entries=entries, feed=feed)


# --------------------------------------------------------------------------
# Google Sheets simulat (date inventate; nu conține portofoliul real)
# --------------------------------------------------------------------------
SHEETS = {
    None: [  # prima foaie: portofoliu
        {"Symbol": "AAPL", "Date": "2025-01-10", "Quantity": 0.31, "AvgPrice": 150.0, "Currency": "USD"},
        {"Symbol": "SAP.DE", "Date": "10-02-2025", "Quantity": "5", "AvgPrice": "100,5", "Currency": "EUR"},
        {"Symbol": "NEWCO", "Date": "2026-06-01", "Quantity": 3, "AvgPrice": 20.0, "Currency": "EUR"},
        {"Symbol": "TLV.RO", "Date": "2024-02-10", "Quantity": 367, "AvgPrice": 14.891, "Currency": "RON"},
        {"Symbol": "NODATA.RO", "Date": "2024-02-10", "Quantity": 100, "AvgPrice": 2.0, "Currency": "RON"},
    ],
    "watchlist": [
        {"Symbol": "MSFT", "TargetPrice": 300, "Notes": "test", "Date": "2026-10-01"},
        {"Symbol": "TLV.RO", "TargetPrice": "25,5", "Notes": "", "Date": ""},   # rând de dinainte de coloana Date
        {"Symbol": "EGLN.L", "TargetPrice": 65, "Notes": "", "Date": ""},       # Londra, dar în EUR (nu pence)
        {"Symbol": "SNP.RO", "TargetPrice": 0.8, "Notes": "", "Date": ""},      # BVB cu fișier „Analiză companii”: scor
    ],
    "BVB": [["Multipli", "Indicator", "TLV", "SNP"], ["", "Multipli de preț", "", ""],
            ["", "P/E TTM ", "8,5", "6,1"], ["", "Rentabilitate capital (ROE)", "22,10%", "#DIV/0!"],
            ["", "EPS TTM", "1,8417 lei", "0,05 lei"]],
    "Tranzactii": [
        ["Date", "Symbol", "Class", "Type", "Quantity", "Price", "Currency", "Fees", "Amount", "Broker", "ID", "Notes"],
        ["2024-01-02 10:00:00", "", "Numerar", "DEPOSIT", "", "", "RON", "0", "5000", "BrokerA", "d1", ""],
        ["2024-01-03 10:00:00", "TLV.RO", "Actiuni RO", "BUY", "100", "20", "RON", "5", "-2005", "BrokerA", "t1", ""],
        ["2024-06-03 10:00:00", "TLV.RO", "Actiuni RO", "BONUS", "10", "", "RON", "0", "0", "BrokerA", "t2", ""],
        ["2024-07-01 10:00:00", "TLV.RO", "Actiuni RO", "DIV", "", "", "RON", "1", "99,5", "BrokerA", "t3", ""],
        ["2024-09-02 10:00:00", "TLV.RO", "Actiuni RO", "SELL", "30", "25", "RON", "3", "747", "BrokerA", "t4", ""],
        ["2024-02-01 10:00:00", "", "Numerar", "DEPOSIT", "", "", "EUR", "0", "1000", "BrokerB", "d2", ""],
        ["2024-02-02 10:00:00", "SAP.DE", "Actiuni UE", "BUY", "2", "150,5", "EUR", "0", "-301", "BrokerB", "e1", ""],
        ["2024-02-05 10:00:00", "R9901AE", "Obligatiuni", "BUY", "3", "99", "EUR", "0", "-297", "BrokerA", "o1", ""],
        ["2024-08-05 10:00:00", "R9901AE", "Obligatiuni", "COUPON", "", "", "EUR", "0", "15", "BrokerA", "o2", ""],
        ["2024-03-01 10:00:00", "", "Numerar", "FX", "", "", "USD", "0", "200", "BrokerB", "f1", ""],
        ["2024-03-04 10:00:00", "AAPL", "Actiuni SUA", "BUY", "0,5", "180", "USD", "0", "-90", "BrokerB", "u1", ""],
        ["2024-05-16 10:00:00", "AAPL", "Actiuni SUA", "DIV", "", "", "USD", "0", "0,12", "BrokerB", "u2", ""],
        ["2024-05-16 10:00:00", "AAPL", "Actiuni SUA", "TAX", "", "", "USD", "0", "-0,01", "BrokerB", "u3", ""],
        ["data greșită", "AAPL", "Actiuni SUA", "BUY", "1", "1", "USD", "0", "-1", "BrokerB", "u4", ""],
    ],
    # preț manual pentru obligațiunea din registrul fals; data de azi, ca să nu apară avertismentul de preț vechi
    "Preturi_manuale": [["Symbol", "Price", "Date", "Quantity", "Currency", "Nominal"],
                        ["R9901AE", "101,25", __import__("datetime").date.today().isoformat()],
                        ["R9903AE", "103,78", __import__("datetime").date.today().isoformat(), "50,0", "EUR", "100"],
                        ["R9902AE", "", ""]],
    # numerarul pe broker (secțiunea Diversificare); sume în format RO, ca în foaia reală
    "Cash": [["Broker", "Currency", "Amount", "Date", "Notes"], ["BrokerA", "RON", "4.710,00 lei", "2026-12-08", ""],
             ["IBRK", "USD", "959,00 $", "2026-12-08", ""], ["BrokerB", "EUR", "", "2026-12-08", ""]],
    # portofoliile model: unul propriu, unul implicit cu suma greșită (trebuie să revină la varianta implicită)
    "Portofolii_model": [["Model", "Componenta", "Symbol", "Pondere", "Data"],
                         ["Al meu", "Acțiuni România", "TVBETETF.RO", "62,5", "2026-12-29"],
                         ["Al meu", "Titluri de stat RO", "TITLURI_RO", "37,5", "2026-12-29"],
                         ["Dinamic", "Aur", "PPFB.DE", "50", "2026-12-29"]],
    # istoric IV la bani sintetic pentru AAPL: 25 de zile, IV 0,20 … 0,44
    "IV_istoric": [["Date", "Symbol", "IV_ATM"]] + [
        [(__import__("datetime").date.today() - __import__("datetime").timedelta(days=40 - i)).isoformat(), "AAPL", (20 + i) / 100]
        for i in range(25)],
    # deținerile Pilon II (jobul de pe server): TLV la 2 fonduri, SNP vândut de NN, un rând fără preț, o acțiune străină
    "Pilon2_detineri": [
        ["Date", "Fond", "ISIN", "Symbol", "Denumire", "Clasa", "Valoare_RON", "Pondere", "Cantitate_derivata",
         "Pret_folosit", "Abatere_intreg", "Data_publicare"],
        ["2026-05-31", "NN", "ROTLVAACNOR1", "TLV.RO", "Banca Transilvania SA", "actiuni", "24000", "1,2", "1000", "24", "0", ""],
        ["2026-06-30", "NN", "ROTLVAACNOR1", "TLV.RO", "Banca Transilvania SA", "actiuni", "30000", "1,4", "1200", "25", "0", ""],
        ["2026-05-31", "NN", "ROSNPPACNOR9", "SNP.RO", "OMV Petrom SA", "actiuni", "400", "0,02", "500", "0,8", "0", ""],
        ["2026-05-31", "NN", "DE0007164600", "SAP.DE", "SAP SE", "actiuni", "999", "0,05", "", "", "", ""],
        ["2026-06-30", "NN", "DE0007164600", "SAP.DE", "SAP SE", "actiuni", "999", "0,05", "", "", "", ""],
        ["2026-06-30", "Vital", "ROTLVAACNOR1", "TLV.RO", "Banca Transilvania SA", "actiuni", "7500", "0,9", "300", "25", "0", "2026-10-14"],
        ["2026-05-31", "Vital", "ROSNPPACNOR9", "SNP.RO", "OMV Petrom SA", "actiuni", "80", "0,01", "100", "0,8", "0", ""],
        ["2026-06-30", "Vital", "ROSNPPACNOR9", "SNP.RO", "OMV Petrom SA", "actiuni", "82", "0,01", "", "", "", ""],
    ],
    "GLOBAL": [["Industrie", "Companii", "Capitalizare", "Preț actiune", "P/E", "ROE", "Recomandare"],
               ["Tech", "AAPL", "2.500.000.000.000 $", "180,5 $", "28,1", "35,2%", "Buy"],
               ["", "SAP", "200.000.000.000€", "150,5€", "#DIV/0!", "-%", "Ține"]],
}


APPENDED = []   # rândurile adăugate de aplicație (foaie, rând), pentru verificări
UPDATED = []      # celulele scrise cu batch_update: (foaie, celulă, valoare, value_input_option)


class FakeWorksheet:
    def __init__(self, name):
        self.name = name

    def get_all_records(self, *a, **k):
        return [dict(r) for r in SHEETS[self.name]]

    def get_all_values(self, *a, **k):
        data = SHEETS[self.name]
        if data and isinstance(data[0], dict):
            return [list(data[0].keys())] + [[str(v) for v in r.values()] for r in data]
        return [list(r) for r in data]

    def append_row(self, row, *a, **k):
        APPENDED.append((self.name, list(row)))
        if self.name in ("Idei_jurnal", "Evenimente_jurnal", "CUSIP_map"):   # rândul rămâne în foaie (se citește înapoi)
            SHEETS[self.name].append(list(row))

    def append_rows(self, rows, *a, **k):
        if self.name in ("Evenimente_jurnal", "CUSIP_map"):    # jurnalul radarului / harta CUSIP: rămân în foaie
            SHEETS[self.name].extend(list(r) for r in rows)
            APPENDED.extend((self.name, list(r)) for r in rows)

    def batch_update(self, data, value_input_option=None, **k):
        from gspread.utils import a1_to_rowcol
        sheet = SHEETS[self.name]
        for item in data:
            UPDATED.append((self.name, item["range"], item["values"][0][0], value_input_option))
            r, c = a1_to_rowcol(item["range"])
            while len(sheet) < r:
                sheet.append([])
            sheet[r - 1] += [""] * (c - len(sheet[r - 1]))
            v = item["values"][0][0]
            sheet[r - 1][c - 1] = f"{v:g}".replace(".", ",") if isinstance(v, float) else str(v)   # format românesc

    def find(self, *a, **k):
        return None

    def delete_rows(self, *a, **k):
        pass


class FakeSpreadsheet:
    sheet1 = FakeWorksheet(None)

    def worksheet(self, name):
        if name not in SHEETS:
            import gspread
            raise gspread.exceptions.WorksheetNotFound(name)
        return FakeWorksheet(name)

    def add_worksheet(self, title, rows=1000, cols=26):
        SHEETS[title] = []
        return FakeWorksheet(title)


# Fișierele „Analiză companii” (Drive): un emitent cu șablon de bancă (sărit) și 8 emitenți cu date cumulate.
COMPANY_FILES = ["0-Dashboard", "TLV", "SNP", "TGN", "SNG", "EL", "H2O", "TEL", "WINE", "DN Agrar"]
_RAW_LABELS = ["Datorii totale", "Cifră de afaceri", "Profit Net", "Profit distribuit", "Ebitda",
               "Rezultat operațional", "Capital propriu (Activ Net)", "Conturi la bănci", "Datorii termen scurt",
               "Datorii termen lung", "Active totale", "Active imobilizate", "Active circulante (curente)",
               "Stocuri", "Creanțe", "Preț curent acțiune", "Nr. de acțiuni emise"]


def _company_sheets(name):
    """(Date Q, Date Anuale) sintetice, ca valorile nevizualizate din Google Sheets."""
    if name == "TLV":
        return [["Criteriu", "Q1 2025"], ["Datorii la clienți (depozite)", 1e9]], [["Criteriu", "2024"]]
    k = 1 + _seed(name) % 7
    sym = f"{name.split()[0].upper()}.RO"
    # Prețul din fișier = prețul pe care îl va folosi aplicația (live reușit sau ultima închidere), ca să nu
    # declanșeze avertismentul de split pe datele sintetice.
    price = _FastInfo(sym).last_price if _seed(sym) % 2 == 0 else float(_ohlcv(sym, 1260)["Close"].iloc[-1])
    q_per = [f"Q{i} {y}" for y in (2024, 2025, 2026) for i in (1, 2, 3)][:-1] + ["Q3 2026"]
    a_per = ["2023", "2024", "2025", "2026", "2025/2024", "Media"]

    def block(periods, annual):
        rows = [["Criteriu"] + periods, ["Marjă netă"] + ["#DIV/0!"] * len(periods)]
        for lab in _RAW_LABELS:
            vals = []
            for j, per in enumerate(periods):
                future = per.startswith("Q3 2026") or per in ("2026", "2025/2024", "Media")
                if future:
                    vals.append(0 if lab != "Preț curent acțiune" else 10)
                    continue
                months = 12 if annual else 3 * int(per[1])
                base = (1 + 0.1 * j) * k * 1e7
                v = {"Cifră de afaceri": base * months, "Profit Net": base * months * 0.1,
                     "Ebitda": base * months * 0.2, "Rezultat operațional": base * months * 0.15,
                     "Profit distribuit": base * 0.5 if annual else 0,
                     "Capital propriu (Activ Net)": 5e8 * k, "Datorii totale": 3e8 * k,
                     "Active totale": 8e8 * k, "Active imobilizate": 5e8 * k, "Active circulante (curente)": 3e8 * k,
                     "Datorii termen scurt": 1e8 * k, "Datorii termen lung": 2e8 * k - j * 1e6,
                     "Stocuri": 5e7, "Creanțe": 8e7, "Conturi la bănci": 6e7,
                     "Preț curent acțiune": price, "Nr. de acțiuni emise": 1e8}[lab]
                vals.append(v)
            rows.append([lab] + vals)
        return rows

    return block(q_per, False), block(a_per, True)


class FakeHTTPClient:
    def request(self, method, url, params=None, **k):
        return types.SimpleNamespace(json=lambda: {"files": [{"id": "folder-1", "name": "Analiză companii"}]})

    def values_batch_get(self, file_id, ranges, params=None):
        q, a = _company_sheets(file_id)
        return {"valueRanges": [{"values": q}, {"values": a}]}


class FakeClient:
    http_client = FakeHTTPClient()

    def open(self, name):
        return FakeSpreadsheet()

    def list_spreadsheet_files(self, title=None, folder_id=None):
        return [{"id": n, "name": n, "modifiedTime": "2026-10-01T00:00:00Z"} for n in COMPANY_FILES]


# --------------------------------------------------------------------------
# Instalarea substitutelor
# --------------------------------------------------------------------------
def install_fakes():
    import feedparser
    import gspread
    import httpx
    import pandas_datareader.data as web
    import yfinance as yf
    from google.oauth2.service_account import Credentials

    yf.Ticker, yf.Tickers, yf.download = FakeTicker, FakeTickers, fake_download
    web.DataReader = fake_fred
    # FRED prin API-ul oficial (data/fred_api.py, 21.12.2026): aceleași serii false, fără rețea și fără cheie
    from data import fred_api
    fred_api.fetch_series = lambda code, start, end, api_key=None, **kw: fake_fred(code, "fred", start, end)[code]
    feedparser.parse = fake_feed
    gspread.authorize = lambda creds: FakeClient()
    Credentials.from_service_account_info = classmethod(lambda cls, info, scopes=None: object())

    # Prețurile live: jumătate reușesc, jumătate eșuează (ca la un 429), fără rețea
    class _Resp:
        def __init__(self, sym):
            self.status_code = 200 if _seed(sym) % 2 == 0 and sym not in NO_DATA else 429
            self._sym = sym

        def json(self):
            return {"chart": {"result": [{"meta": {"regularMarketPrice": _FastInfo(self._sym).last_price}}]}}

    class _AsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **k):
            return _Resp(url.split("/chart/")[1].split("?")[0])

    httpx.AsyncClient = _AsyncClient

    # BCE: randamentul titlurilor de stat RO pe 10 ani (rata fără risc pentru RON)
    import requests

    EUROSTAT_ROBOR = {"id": ["freq", "int_rt", "geo", "time"], "size": [1, 1, 1, 2],
                      "dimension": {"time": {"category": {"index": {"2026-07": 0, "2026-08": 1}}}},
                      "value": {"0": 6.02, "1": 5.87}}

    def _bnr_xml(days):
        cubes = "".join(f'<Cube date="{d:%Y-%m-%d}"><Rate currency="EUR">{5.0 + i * 0.01:.4f}</Rate>'
                        f'<Rate currency="USD">{4.4 + i * 0.01:.4f}</Rate><Rate currency="HUF" multiplier="100">1.3{i}</Rate></Cube>'
                        for i, d in enumerate(days))
        return ('<?xml version="1.0" encoding="utf-8"?><DataSet xmlns="http://www.bnr.ro/xsd"><Body>'
                f'<OrigCurrency>RON</OrigCurrency>{cubes}</Body></DataSet>').encode()

    def fake_requests_get(url, *a, **k):
        if "bnr.ro" in url:                     # cursurile BNR: anul trecut indisponibil (ramura de eroare)
            if f"nbrfxrates{TODAY.year - 1}" in url:
                raise requests.ConnectionError("BNR anul trecut indisponibil în testul de fum")
            days = ([pd.Timestamp(TODAY) - pd.Timedelta(days=d) for d in (3, 2, 1)] if "10days" in url
                    else [pd.Timestamp(TODAY) - pd.DateOffset(months=2), pd.Timestamp(TODAY) - pd.Timedelta(days=4)])
            return types.SimpleNamespace(status_code=200, content=_bnr_xml(sorted(days)), raise_for_status=lambda: None)
        if "api.stlouisfed.org" in url:          # calendarul FRED (releases/dates): 2 publicări urmărite + una neurmărită
            assert k.get("params", {}).get("api_key") == FAKE_FRED_KEY
            d0 = pd.Timestamp(TODAY)
            rel = [{"release_id": 50, "release_name": "Employment Situation", "date": f"{d0 + pd.Timedelta(days=1):%Y-%m-%d}"},
                   {"release_id": 10, "release_name": "Consumer Price Index", "date": f"{d0 + pd.Timedelta(days=7):%Y-%m-%d}"},
                   {"release_id": 18, "release_name": "H.15 Selected Interest Rates", "date": f"{d0:%Y-%m-%d}"}]
            return types.SimpleNamespace(status_code=200, json=lambda: {"release_dates": rel}, raise_for_status=lambda: None)
        if "ec.europa.eu/eurostat" in url:      # ROBOR 3M (Eurostat irt_st_m)
            return types.SimpleNamespace(status_code=200, text="", json=lambda: EUROSTAT_ROBOR, raise_for_status=lambda: None)
        if "data-api.ecb.europa.eu" not in url:
            raise requests.ConnectionError("fără rețea în testul de fum")
        ok = lambda: None
        months = pd.period_range(end=pd.Period(TODAY, "M") - 1, periods=15, freq="M")
        if "/EXR/" in url:                      # cursurile de referință BCE (EUR/RON, EUR/USD), zilnic, cu variație
            days = pd.bdate_range(end=TODAY, periods=700)
            base, amp = (4.95, 0.05) if ".RON." in url else (1.08, 0.04)
            return types.SimpleNamespace(status_code=200, raise_for_status=ok, text="KEY,TIME_PERIOD,OBS_VALUE\n" + "".join(
                f"X,{d:%Y-%m-%d},{base + amp * np.sin(i / (17.0 if '.RON.' in url else 11.0)):.4f}\n" for i, d in enumerate(days)))
        if "/FM/" in url:                       # dobânda de depozit BCE, zilnic
            days = pd.bdate_range(end=TODAY, periods=300)
            return types.SimpleNamespace(status_code=200, raise_for_status=ok, text="KEY,TIME_PERIOD,OBS_VALUE\n" + "".join(
                f"X,{d:%Y-%m-%d},{2.0 if i > 150 else 2.25}\n" for i, d in enumerate(days)))
        if "/IRS/M.DE" in url or "ICP/" in url:   # Bund 10 ani / inflația HICP (cheia nouă HICP și cea veche ICP), lunar
            base = 2.6 if "/IRS/" in url else (5.0 if "M.RO" in url else 2.1)
            return types.SimpleNamespace(status_code=200, raise_for_status=ok, text="KEY,TIME_PERIOD,OBS_VALUE\n" + "".join(
                f"X,{m_},{base + 0.01 * i:.2f}\n" for i, m_ in enumerate(months)))
        if "/IRS/M.RO" in url and "lastNObservations" in str(k.get("params", {})) and k["params"]["lastNObservations"] >= 30:
            return types.SimpleNamespace(status_code=200, raise_for_status=ok, text="KEY,TIME_PERIOD,OBS_VALUE\n" + "".join(
                f"X,{m_},{7.0 + 0.02 * i:.2f}\n" for i, m_ in enumerate(months)))
        if "/YC/" in url:                       # curba AAA a zonei euro, 10 ani − 3 luni, zilnic
            return types.SimpleNamespace(status_code=200, text="KEY,TIME_PERIOD,OBS_VALUE\nX,2026-10-20,0.61\nX,2026-10-21,0.64\n")
        return types.SimpleNamespace(status_code=200, text="KEY,TIME_PERIOD,OBS_VALUE\nX,2026-07,7.25\nX,2026-08,7.12\n")

    requests.get = fake_requests_get

    # Modele grele înlocuite cu substitute (nu testăm aici calitatea predicțiilor)
    prophet = types.ModuleType("prophet")

    class Prophet:
        def __init__(self, **k):
            pass

        def add_regressor(self, name):
            pass

        def fit(self, df):
            self._df = df

        def make_future_dataframe(self, periods):
            last = self._df["ds"].iloc[-1]
            fut = pd.date_range(last + pd.Timedelta(days=1), periods=periods)
            return pd.DataFrame({"ds": list(self._df["ds"]) + list(fut)})

        def predict(self, future):
            y = float(self._df["y"].iloc[-1])
            return future.assign(yhat=y, yhat_upper=y * 1.1, yhat_lower=y * 0.9)

    prophet.Prophet = Prophet
    sys.modules["prophet"] = prophet

    transformers = types.ModuleType("transformers")
    transformers.pipeline = lambda *a, **k: (lambda text: [{"label": "positive", "score": 0.8}])
    sys.modules["transformers"] = transformers


# --------------------------------------------------------------------------
# Rularea
# --------------------------------------------------------------------------
FAKE_FRED_KEY = "0" * 32

EXPECTED_MESSAGES = (
    "Date SUA întârziate",                        # scenariul cu ultimele ședințe lipsă (24.12.2026)
    "(prag absolut 45%, netestat)", "(prag absolut 20%, netestat)",   # nivelul IV la bani pe lanțul sintetic
    "(netestat):** call-urile", "DIVERGENȚĂ (netestat)", "PESIMISM ÎN OPȚIUNI (netestat)", "NEUTRU (netestat)",  # verdict put/call
    "Fără opțiuni listate în Yahoo", "Yahoo nu a trimis lista de expirări", "Nicio expirare cu 20–45", "Greeks N/A",   # simboluri fără opțiuni sau fără cotații
    "Simbol invalid sau date indisponibile",      # simbolul INVALID
    "e deja în jurnal azi",                       # Idei și strategii: a doua salvare a aceleiași idei în aceeași zi
    "Ședința e în desfășurare",                   # Rezumatul Zilei rulat în timpul ședinței (depinde de ceas)
    "Foaia BVB nu mai are rândurile așteptate",    # foaia BVB simulată are doar 3 rânduri de indicatori
    "Fără preț disponibil pentru",                 # NODATA.RO în portofoliu
    "Marja de siguranță indisponibilă",            # DCF neaplicabil (sector financiar, FCF negativ, fără situații)
    "DCF: Valoarea terminală reprezintă",          # avertisment informativ: pondere mare a valorii terminale
    "DCF: Capex-ul consumă", "DCF: FCF-ul curent este",   # avertisment informativ: FCF deformat
    "DCF: Diferența dintre rata de scont",         # avertisment informativ: beta mic pe datele sintetice
    "SUPRAEVALUARE CRITICĂ",                       # verdict informativ: DCF sub preț pe datele sintetice
    "Datele despre acționari sunt momentan",       # fără date de acționariat
    "ACTIVITATE INSTITUȚIONALĂ EXTREMĂ",           # avertisment informativ de volum
    "STRATEGIE SHORT VOL", "ALERTA IV",            # avertismente informative de opțiuni
    "Concentrare mare",                            # avertisment informativ de portofoliu
    "Scenariile marcate sunt INCOMPLETE",          # Diversificare/Stres: titlul simulat n-are scadență și cupon
    "Risc Ridicat",                                # avertisment informativ Sortino
    "Sortino sub 1", "Sortino între 1 și 2",       # avertisment informativ Sortino (TWR pe monedă)
    "Istoricul real al pozițiilor în",            # tab fără registru reconstruibil în datele de test
    "Prea puține zile cu randament în fereastra", # fereastră scurtă în datele de test
    "Acțiuni și obligațiuni:", "Aur și dolar:", "MOD DEFENSIV",   # texte informative macro
    "AI-ul nu a găsit o soluție convergentă",      # optimizator pe date sintetice
    # titluri de secțiune afișate cu st.error / st.warning / st.success (nu sunt erori)
    "Vulnerabilități (Potential Risks)", "PUNCTE SLABE", "OPORTUNITĂȚI", "Cea mai slabă lună",
    "Companii Small-Cap", "AMENINȚĂRI",
    "Yahoo nu a trimis rezumatul companiei",       # banner: indicatori calculați din situațiile financiare
    "Yahoo nu a trimis datele fundamentale",       # banner pentru simbolurile fără fundamentale
    "e deja în watchlist",                         # smoke-ul încearcă intenționat un duplicat
    "Yahoo nu are preț pentru NODATA",             # ... și un simbol fără preț
    "zile comune de tranzacționare; sunt necesare",  # tabul EUR din datele de test: o poziție listată de 60 de zile
    "Sunt necesare cel puțin 2 active cu istoric",  # tabul RON din datele de test are un singur simbol cu preț
)


def _ro_num(text):
    """„+1,39”, „7,28%”, „1.250,5000” → float; „N/A” → None (tabelele afișate ca text în format românesc)."""
    if text == "N/A":
        return None
    return float(str(text).replace("%", "").replace("+", "").replace(".", "").replace(",", "."))


def _collect_app_warnings():
    """Avertismentele Python (pandas FutureWarning, DeprecationWarning etc.) emise din codul aplicației
    (nu din biblioteci și nu din teste) se adună aici; la final smoke-ul pică dacă există vreunul."""
    found = []
    repo = os.path.realpath(APP_DIR) + os.sep
    tests_dir = os.path.join(repo, "tests") + os.sep
    original = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        path = os.path.realpath(filename or "")
        if path.startswith(repo) and not path.startswith(tests_dir):
            found.append(f"{os.path.relpath(path, repo)}:{lineno}: {category.__name__}: {str(message)[:200]}")
        original(message, category, filename, lineno, file, line)

    warnings.simplefilter("always")
    warnings.showwarning = show
    return found


# --------------------------------------------------------------------------
# SEC EDGAR / OpenFIGI (Fonduri SUA): rapoarte 13F sintetice, fără rețea
# --------------------------------------------------------------------------
def _info_xml(rows):
    items = "".join(
        f"<infoTable><nameOfIssuer>{n}</nameOfIssuer><titleOfClass>{c}</titleOfClass><cusip>{cu}</cusip>"
        f"<value>{v}</value><shrsOrPrnAmt><sshPrnamt>{sh}</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>"
        f"{'<putCall>' + pc + '</putCall>' if pc else ''}<investmentDiscretion>SOLE</investmentDiscretion></infoTable>"
        for n, c, cu, v, sh, pc in rows)
    return f'<informationTable xmlns="x">{items}</informationTable>'.encode()


SEC_CURR = [("APPLE INC", "COM", "037833100", 6_000_000_000, 20_000_000, None),
            ("ALPHABET INC", "CAP STK CL A", "02079K305", 2_000_000_000, 8_000_000, None),
            ("ALPHABET INC", "CAP STK CL C", "02079K107", 1_000_000_000, 4_000_000, None),
            ("NECUNOSCUT CO", "COM", "999999999", 500_000_000, 1_000_000, None),
            ("APPLE INC", "COM", "037833100", 10_000_000, 30_000, "Call")]
SEC_PREV = [("APPLE INC", "COM", "037833100", 5_000_000_000, 22_000_000, None),
            ("ALPHABET INC", "CAP STK CL A", "02079K305", 900_000_000, 4_000_000, None),
            ("VECHI CORP", "COM", "888888888", 300_000_000, 3_000_000, None)]
SEC_CALLS = []


def _install_sec_fakes():
    from analytics import sec_13f
    from data import cusip_map, sec_edgar, sec_funds

    names = dict(zip(sec_funds.managers_frame()["CIK"], sec_funds.managers_frame()["Fond"]))

    def fake_load_manager(client, cik, n=2):
        SEC_CALLS.append(cik)
        assert client.user_agent == "Terminal Investitii test@exemplu.ro"
        if cik == "1040273":                       # Third Point: ramura de eroare
            raise sec_edgar.EdgarError("HTTP 503 în testul de fum")
        name = "ALT NUME LLC" if cik == "1061768" else names[cik].upper() + " LLC"   # Baupost: CIK de verificat
        qs = []
        for period, filed, rows in (("2026-09-30", "2026-11-14", SEC_CURR), ("2026-06-30", "2026-08-14", SEC_PREV)):
            qs.append({"period": period, "filing_date": filed, "last_filing_date": filed, "accession": "x",
                       "filer_name": name, "info": sec_13f.parse_info_table(_info_xml(rows)), "problems": []})
        return name, qs[:n], []

    def fake_openfigi(cusips, api_key=None, session=None, sleep=None):
        known = {"037833100": ("AAPL", "APPLE INC"), "02079K305": ("GOOGL", "ALPHABET INC-CL A"),
                 "02079K107": ("GOOG", "ALPHABET INC-CL C")}
        return {c: known[c] for c in cusips if c in known}, [c for c in cusips if c not in known]

    sec_funds.load_manager = fake_load_manager
    cusip_map.openfigi_lookup = fake_openfigi

    from data import sec_xbrl

    def fake_xbrl(client, symbol):
        """AAPL: 11 exerciții sintetice în formatul companyfacts (venit +10%/an); restul: simbol absent din lista SEC."""
        if symbol != "AAPL":
            return None, None
        def fy(y, v, unit_scale=1.0):
            return {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": v * unit_scale, "form": "10-K",
                    "filed": f"{y + 1}-02-20", "accn": f"a{y}"}
        ys = range(2015, 2026)
        g = {
            "Revenues": {"USD": [fy(y, 100e9 * 1.10 ** (y - 2015)) for y in ys]},
            "NetIncomeLoss": {"USD": [fy(y, 20e9 * 1.08 ** (y - 2015)) for y in ys]},
            "EarningsPerShareDiluted": {"USD/shares": [fy(y, 2.0 * 1.08 ** (y - 2015)) for y in ys]},
            "WeightedAverageNumberOfDilutedSharesOutstanding": {"shares": [fy(y, 10e9) for y in ys]},
            "NetCashProvidedByUsedInOperatingActivities": {"USD": [fy(y, 30e9 + 1e9 * (y - 2015)) for y in ys]},
            "PaymentsToAcquirePropertyPlantAndEquipment": {"USD": [fy(y, 5e9) for y in ys]},
            "CommonStockDividendsPerShareDeclared": {"USD/shares": [fy(y, 0.5 + 0.05 * (y - 2015)) for y in ys]},
            "StockholdersEquity": {"USD": [{"end": f"{y}-12-31", "val": 50e9 + 5e9 * (y - 2015), "form": "10-K",
                                            "filed": f"{y + 1}-02-20", "accn": f"a{y}"} for y in ys]},
        }
        return 320193, {"facts": {"us-gaap": {k: {"units": v} for k, v in g.items()}}}

    sec_xbrl.load_for_symbol = fake_xbrl


def main():
    install_fakes()
    _install_sec_fakes()
    app_warnings = _collect_app_warnings()
    from streamlit.testing.v1 import AppTest

    problems, notes = [], []

    def check(at, label, expected=()):   # `expected`: mesaje normale doar la pasul acesta
        for exc in at.exception:
            problems.append(f"[{label}] EXCEPȚIE: {exc.message}\n{''.join(exc.stack_trace or [])[-1200:]}")
        for kind in ("error", "warning"):
            for el in getattr(at, kind):
                text = str(el.value)
                bucket = notes if any(m in text for m in (*EXPECTED_MESSAGES, *expected)) else problems
                bucket.append(f"[{label}] st.{kind}: {text[:200]}")
        # HTML în st.markdown: o linie goală urmată de o linie indentată cu 4+ spații transformă
        # restul blocului în cod (Daniel a văzut `<li style=...>` afișat ca text, 13.10.2026).
        for el in at.markdown:
            text = str(el.value)
            if "<li" in text and re.search(r"\n[ \t]*\n {4,}<", text):
                problems.append(f"[{label}] HTML afișat ca bloc de cod: {text[:120]!r}")

    at = AppTest.from_file(os.path.join(APP_DIR, "app.py"), default_timeout=300)
    at.secrets["gcp_service_account"] = {"type": "service_account"}
    at.secrets["FRED_API_KEY"] = FAKE_FRED_KEY   # cheie falsă: calendarul macro rulează pe răspunsul fals de mai sus
    at.secrets["sec_user_agent"] = "Terminal Investitii test@exemplu.ro"
    at.run()
    check(at, "1. Știri")

    radio = lambda: at.sidebar.radio[0]

    radio().set_value("2. Analiză Companie").run()
    check(at, "2. Companie AAPL (date complete)")
    has_global = lambda: any("Scor fundamental (descriptiv" in str(h.value) for h in at.subheader)
    assert has_global(), "lipsește secțiunea Scor fundamental la AAPL"
    comp_df = next((d.value for d in at.dataframe if "Componentă" in getattr(d.value, "columns", [])), None)
    assert comp_df is not None, "lipsește tabelul cu componentele scorului fundamental la AAPL"
    by_comp = dict(zip(comp_df["Componentă"], comp_df["Notă"]))
    assert "E/P față de AAA" in by_comp, f"lipsește componenta E/P față de AAA: {list(by_comp)}"
    assert by_comp.get("GN (Graham)") == "informativ", f"GN trebuie să fie informativ: {by_comp.get('GN (Graham)')}"
    print(f"AAPL componente: {by_comp}")
    # cardurile Interval / Evoluție Azi: cu istoric, valoare și variație (nu N/A, nu „0,00 (0,00%)”)
    iv = next(m for m in at.metric if m.label.startswith("Interval ("))
    day_card = next(m for m in at.metric if m.label == "Evoluție Azi")
    assert iv.value != "N/A" and iv.delta and day_card.delta, (iv.value, iv.delta, day_card.delta)
    print("Interval / Azi:", iv.value, iv.delta, "|", day_card.value, day_card.delta)
    assert any("⏱️ Pagina a rulat complet în" in str(c.value) for c in at.caption), "Analiză: lipsește timpul paginii"
    page_text = lambda: " ".join(str(e.value) for e in list(at.markdown) + list(at.caption) + list(at.info) + list(at.success) + list(at.error) + list(at.warning))
    curve_expect = {"AAPL": "SUA, titluri de stat 10 ani 4,20% − 3 luni 3,99%", "SAP.DE": "zona euro, curba titlurilor de stat AAA",
                    "SNP.RO": "România, titluri de stat 10 ani 7,12% (BCE) − ROBOR 3M 5,87% (Eurostat), 2026-08"}
    assert curve_expect["AAPL"] in page_text(), "lipsește curba SUA în ratingul AAPL"
    news_caps = [str(c.value) for c in at.caption if "Media contribuțiilor de mai sus" in str(c.value)]
    if news_caps:   # fluxul substitut poate să nu aibă știri despre AAPL; când are, lista reface scorul cardului
        assert "= scorul din cardul „Analiză Sentiment AI”" in news_caps[0], news_caps[0]
        print("Știri AAPL:", news_caps[0][:60])
    else:
        print("Știri AAPL: fără știri în fluxul substitut (media contribuțiilor nu se afișează)")
    metric_labels = [str(m.label) for m in at.metric]
    assert "Delta call / put" in metric_labels, f"lipsesc greeks la AAPL: {metric_labels}"
    rank_metric = next((m for m in at.metric if str(m.label) == "IV Rank"), None)
    assert rank_metric is not None and str(rank_metric.value) != "N/A", f"IV Rank lipsește la AAPL: {rank_metric and rank_metric.value}"
    assert "25 zile de istoric" in str(rank_metric.delta), f"numărul de zile din IV_istoric: {rank_metric.delta}"
    raw_bold = [str(m.value)[-120:] for m in at.markdown if "<div" in str(m.value) and "(netestat):" in str(m.value) and "**" in str(m.value)]
    assert not raw_bold, f"casete HTML cu ** neinterpretat: {raw_bold}"
    assert "expirarea **" in page_text() and "zile; aleasă din 20–45" in page_text(), "lipsește expirarea 20–45 de zile la AAPL"

    def master_matches_top(sym):
        """„Verdict final”: pasul 1 are exact eticheta și scorul din secțiunea de scor de sus; verdictul vine din
        tabelul de reguli; pașii 3 (criteriile tale) și 4 (evaluare) există."""
        mets = {m.label: m for m in at.metric}
        p1 = mets.get("Pasul 1 · Fundamental")
        assert p1 is not None, f"lipsește verdictul final la {sym}"
        label, detail = str(p1.value), str(p1.delta)
        texts = [str(m.value) for m in at.markdown]
        top = [t for t in texts if label in t and detail in t]
        assert top, f"pasul 1 din verdict ({label} {detail}) diferă de secțiunea de scor la {sym}"
        from analytics.decision import final_verdict
        expect = final_verdict(label, None)[0]
        banner = [t for t in texts if "Verdict (descriptiv)" in t]
        assert banner, f"lipsește bannerul verdictului la {sym}"
        if label.startswith("PROFIL "):              # SUA/UE (01.12.2026): „PROFIL … · TREND …”, trendul depinde de moment
            expect = f"{label} · TREND "
            assert expect in banner[0] and "CUMPĂR" not in banner[0] and "EVITĂ" not in banner[0], \
                f"verdict {sym}: {label} → {expect}, pe pagină: {banner[0][:300]!r}"
        elif label != "FAVORABIL":                   # la FAVORABIL eticheta depinde și de moment
            assert expect in banner[0], f"verdict {sym}: {label} → {expect}, pe pagină: {banner[0][:300]!r}"
        assert "Pasul 3 · Criteriile tale" in mets and "Pasul 4 · Evaluare (DCF)" in mets, f"lipsesc pașii 3–4 la {sym}"
        assert any(str(e.label).startswith("Criteriile tale") for e in at.expander), f"lipsește tabelul criteriilor la {sym}"
        print(f"{sym} verdict: {label} {detail} | criterii {mets['Pasul 3 · Criteriile tale'].value} | "
              f"evaluare {mets['Pasul 4 · Evaluare (DCF)'].value}")

    alpha_aapl = next((m for m in at.metric if m.label == "Alpha (1Y)"), None)
    alpha_help = alpha_aapl.proto.help if alpha_aapl is not None else ""
    assert "SPY" in alpha_help and "rată fără risc" in alpha_help, f"alpha AAPL: {alpha_help!r}"
    print(f"AAPL alpha: {alpha_help}")
    master_matches_top("AAPL")
    # Faza 3b: cardul „Creștere” la AAPL din 10-K-urile SEC (false): 3/5/10 ani + consecvență, sursa SEC
    ta = next((d.value for d in at.dataframe if "Consecvență" in getattr(d.value, "columns", [])), None)
    assert ta is not None, "cardul Creștere AAPL fără tabelul SEC (coloana Consecvență)"
    rev = ta[(ta["Indicator"] == "Cifră de afaceri") & (ta["Măsură"] == "total")].iloc[0]
    assert (rev["3 ani"], rev["5 ani"], rev["10 ani"], rev["Consecvență"]) == ("10,0%", "10,0%", "10,0%",
                                                                                "10 din 10 ani"), rev.to_dict()
    assert "rapoartele 10-K depuse la SEC" in page_text(), "lipsește sursa SEC sub tabelul A"
    print(f"Creștere AAPL (SEC): {ta.head(4).to_dict('records')}")
    for sym in ("TLV.RO", "SNP.RO", "SAP.DE", "EURO.PA", "LOSS", "NEWCO", "EMPTY", "INVALID"):
        at.sidebar.text_input[0].set_value(sym).run()
        check(at, f"2. Companie {sym}")
        if sym in ("SAP.DE", "EURO.PA", "LOSS", "NEWCO"):      # LOSS = emitent financiar: P/BV față de ROE
            assert has_global(), f"lipsește secțiunea Scor fundamental la {sym}"
        if sym in ("TLV.RO", "SNP.RO"):   # dividendul BVB din fișierul companiei, nu din Yahoo
            div_m = next((m for m in at.metric if m.label == "Dividend (Randament)"), None)
            print(f"{sym} dividend: {div_m and div_m.value} | {div_m and div_m.proto.help[-160:]}")
            if sym == "SNP.RO":
                assert div_m is not None and "Analiză companii" in div_m.proto.help and div_m.value != "N/A", \
                    f"dividend SNP.RO: {div_m and div_m.value}"
        if sym == "EURO.PA":     # alpha UE: față de Euro Stoxx 50, nu față de SPY
            alpha_m = next((m for m in at.metric if m.label == "Alpha (1Y)"), None)
            alpha_help = alpha_m.proto.help if alpha_m is not None else ""
            assert "Euro Stoxx 50" in alpha_help and "SPY" not in alpha_help, f"alpha EURO.PA: {alpha_help!r}"
            print(f"EURO.PA alpha: {alpha_help}")
        if sym == "EURO.PA":     # EUR: AAA = Bund + marja AAA − GS10 din SUA, pe aceeași lună
            df_c = next((d.value for d in at.dataframe if "Componentă" in getattr(d.value, "columns", [])), None)
            ep_txt = dict(zip(df_c["Componentă"], df_c["Explicație"])).get("E/P față de AAA", "") if df_c is not None else ""
            assert "FRED AAA − GS10" in ep_txt, f"proxy AAA EUR fără marja pe aceeași lună: {ep_txt!r}"
            print(f"EURO.PA E/P: {ep_txt}")
        if sym in ("TLV.RO", "SNP.RO"):
            assert not has_global(), f"secțiunea Scor fundamental nu trebuie să apară la {sym}"
        if sym in ("SAP.DE", "SNP.RO", "LOSS"):      # cardul „Creștere și sursa randamentului”
            assert any("Creștere și sursa randamentului" in str(h.value) for h in at.subheader), f"lipsește cardul Creștere la {sym}"
            tb = next((d.value for d in at.dataframe if "Diferență (pp/an)" in getattr(d.value, "columns", [])), None)
            ta = next((d.value for d in at.dataframe if "Măsură" in getattr(d.value, "columns", [])), None)
            assert tb is not None and list(tb["Perioada"]) == ["3 ani", "5 ani", "10 ani"], tb
            print(f"Creștere {sym}: B={tb.to_dict('records')[:1]} | A={None if ta is None else ta.head(3).to_dict('records')}")
        if sym in curve_expect:
            assert curve_expect[sym] in page_text(), f"lipsește curba pieței în ratingul {sym}"
        if sym in ("SAP.DE", "SNP.RO"):
            master_matches_top(sym)
        if sym == "TLV.RO":     # cardul Pilon II: cantitățile recalculate cu prețurile (false) de azi, ca în aplicație
            assert any("Fonduri de pensii Pilon II" in str(h.value) for h in at.subheader), "lipsește cardul Pilon II"
            p2m = {m.label: m for m in at.metric}
            exp_q, exp_dq = expected_pilon2_tlv()
            assert p2m["Deținere Pilon II"].value == exp_q, (p2m["Deținere Pilon II"].value, exp_q)
            assert p2m["Δ față de raportul anterior"].value == exp_dq, (p2m["Δ față de raportul anterior"].value, exp_dq)
            assert p2m["Fonduri care dețin"].value == "2 din 2" and "Calcul:" in p2m["Deținere Pilon II"].proto.help
            print("Pilon II TLV.RO:", p2m["Deținere Pilon II"].value, p2m["Δ față de raportul anterior"].value,
                  p2m["Δ față de raportul anterior"].delta)
        if sym == "SAP.DE":
            assert not any("Fonduri de pensii Pilon II" in str(h.value) for h in at.subheader), "cardul Pilon II doar la .RO"
        if sym == "SNP.RO":
            assert any("Decizie BVB" in str(h.value) for h in at.subheader), "lipsește secțiunea Decizie BVB"
            at.button(key="bvb_files_reload").click().run()
            check(at, "2. Companie SNP.RO după recitirea fișierelor")
    at.sidebar.text_input[0].set_value("AAPL").run()
    for opt in ("1 Lună", "5 Ani"):
        at.selectbox[0].set_value(opt).run()
        check(at, f"2. Companie AAPL interval {opt}")

    # Seriile FRED/BCE cerute de Piață globală trebuie să fie toate în lista de preîncărcare (data/global_sources.py);
    # altfel o serie nouă se cere din nou secvențial (21.12.2026). Se înregistrează la nivelul pazei (source_guard),
    # apelată la fiecare rulare, indiferent de cache.
    from data import source_guard as _sg
    from data.global_sources import GLOBAL_ECB, GLOBAL_FRED
    _src_rec = {"on": False, "seen": set()}
    _sg_orig = _sg.fetch_with_fallback

    def _sg_record(key, fetch, load_saved, now=None):
        if _src_rec["on"] and fetch.__closure__:
            cells = dict(zip(fetch.__code__.co_freevars, (c.cell_contents for c in fetch.__closure__)))
            if key.startswith("FRED ") and "code" in cells:
                _src_rec["seen"].add(("FRED", cells["code"], cells["days"]))
            elif key.startswith("BCE ") and "key" in cells:
                _src_rec["seen"].add(("BCE", cells["key"], cells["n_obs"]))
        return _sg_orig(key, fetch, load_saved, now)
    _sg.fetch_with_fallback = _sg_record

    # Calendarul FRED și fișierele BNR intră și ele în preîncărcare (21.12.2026): pe Piață globală, o cerere reușită
    # pentru ele pe firul principal (nu pe un fir „prefetch”) înseamnă că preîncărcarea nu a cerut exact același lucru.
    import threading as _th
    import requests
    _net_rec = {"on": False, "main_ok": [], "prefetch_ok": 0}
    _get_orig = requests.get

    def _get_record(url, *a, **k):
        resp = _get_orig(url, *a, **k)            # o excepție urcă nefiind înregistrată: eșecurile nu intră în cache
        if _net_rec["on"] and ("bnr.ro" in url or "api.stlouisfed.org" in url):
            if _th.current_thread().name.startswith("prefetch"):
                _net_rec["prefetch_ok"] += 1
            else:
                _net_rec["main_ok"].append(url.split("?")[0])
        return resp
    requests.get = _get_record

    for section in ("3. Portofoliu", "4. Piață Globală", "5. Import Date", "6. Rezumatul Zilei",
                    "7. Scanner Volum", "8. Watchlist"):
        _src_rec["on"] = _net_rec["on"] = section == "4. Piață Globală"
        radio().set_value(section).run()
        _src_rec["on"] = _net_rec["on"] = False
        check(at, section)
        if section == "4. Piață Globală":
            listed = {("FRED", c, d) for c, d in GLOBAL_FRED} | {("BCE", k, n) for k, n in GLOBAL_ECB}
            missing = sorted(_src_rec["seen"] - listed)
            if missing:
                problems.append(f"[4. Piață Globală] serii cerute care lipsesc din data/global_sources.py: {missing}")
            print(f"Piață globală: {len(_src_rec['seen'])} serii FRED/BCE cerute, toate în lista de preîncărcare: {not missing}")
            if _net_rec["main_ok"]:
                problems.append(f"[4. Piață Globală] calendar FRED / BNR cerute secvențial după preîncărcare: "
                                f"{sorted(set(_net_rec['main_ok']))}")
            print(f"Piață globală: calendar FRED / BNR — {_net_rec['prefetch_ok']} cereri reușite în preîncărcare, "
                  f"{len(_net_rec['main_ok'])} pe firul principal")
        if section == "6. Rezumatul Zilei":
            # data ședinței, BET proxy, VIX/VIX3M, lățimea pe o zi; scorurile vechi (Fear & Greed, Pulsul BVB) au ieșit
            mets = {m.label: str(m.value) for m in at.metric}
            print("Rezumat:", {k: mets[k] for k in mets if k.startswith(("BET", "VIX", "Lățime", "RSP", "S&P"))})
            for lbl in ("BET (proxy: ETF TVBETETF)", "Mișcarea BET în σ", "VIX / VIX3M", "RSP − SPY (o zi)", "S&P 500"):
                assert lbl in mets and mets[lbl] != "N/A", (lbl, mets.get(lbl))
            assert any("Ultima ședință:" in str(e.value) for e in at.markdown), "lipsește data ultimei ședințe"
            assert any("⏱️ Pagina a rulat complet în" in str(c.value) for c in at.caption), "Rezumat: lipsește timpul paginii"
            sig_tabs = [getattr(d.value, "data", d.value) for d in at.dataframe if "σ" in getattr(getattr(d.value, "data", d.value), "columns", [])]
            assert len(sig_tabs) >= 3, "lipsesc topurile cu σ"
            all_text = " ".join(str(e.value) for e in list(at.markdown) + list(at.info) + list(at.caption))
            assert "Sentimentul Wall Street" not in all_text and "Pulsul Pieței" not in all_text, "scorurile vechi încă afișate"
            # etapa B, „Portofoliul meu azi”, totul în lei: acțiuni (TLV.RO, SAP.DE, AAPL) + titlul de stat R9901AE + numerar
            for lbl in ("Valoare totală azi (lei)", "Acțiuni și ETF", "Titluri de stat", "Numerar"):
                assert lbl in mets and mets[lbl] != "N/A", (lbl, mets.get(lbl))
            pday = next((getattr(d.value, "data", d.value) for d in at.dataframe if "Contribuție" in
                         getattr(getattr(d.value, "data", d.value), "columns", [])), None)
            cash_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if "Numerar" in
                           getattr(getattr(d.value, "data", d.value), "columns", [])), None)
            assert pday is not None and cash_t is not None, "lipsește tabelul „Portofoliul meu azi” sau numerarul"
            print("Portofoliul azi:", {k: mets[k] for k in ("Valoare totală azi (lei)", "Acțiuni și ETF", "Titluri de stat", "Numerar")},
                  pday[["Simbol", "Piață", "P/L (lei)", "Contribuție", "Valoare (lei)", "Stare"]].values.tolist(),
                  cash_t.values.tolist())
            assert set(pday["Simbol"]) == {"TLV", "SAP.DE", "AAPL", "R9901AE"}, list(pday["Simbol"])
            assert "P/L (monedă)" not in pday.columns, "sumele din Rezumat trebuie să fie doar în lei"
            assert not pday.isna().any().any() and not cash_t.isna().any().any(), "celule nule (se afișează „None”)"
            lei = lambda t: _ro_num(t.replace(" lei", ""))
            eq_rows, bond_rows = pday[pday["Piață"] != "Titluri de stat"], pday[pday["Piață"] == "Titluri de stat"]
            assert abs(sum(lei(v) for v in eq_rows["Valoare (lei)"]) - lei(mets["Acțiuni și ETF"])) <= 0.5 * (len(eq_rows) + 1)
            assert abs(sum(lei(v) for v in bond_rows["Valoare (lei)"]) - lei(mets["Titluri de stat"])) <= 0.5 * (len(bond_rows) + 1)
            assert abs(sum(lei(v) for v in cash_t["Valoare (lei)"]) - lei(mets["Numerar"])) <= 0.5 * (len(cash_t) + 1)
            parts = sum(lei(mets[k]) for k in ("Acțiuni și ETF", "Titluri de stat", "Numerar"))
            assert abs(parts - lei(mets["Valoare totală azi (lei)"])) <= 1.5, (parts, mets["Valoare totală azi (lei)"])
            ok_rows = pday[pday["Stare"] == ""]
            if len(ok_rows):
                tot_pp = sum(_ro_num(v.replace(" pp", "")) for v in ok_rows["Contribuție"])
                eq_delta = next(m.delta for m in at.metric if m.label == "Acțiuni și ETF")      # „-276 lei · -0,83%”
                assert abs(tot_pp - _ro_num(eq_delta.split(" · ")[1])) <= 0.011 * len(ok_rows), (tot_pp, eq_delta)
            # Wall Street: valoarea tranzacționată în lei (cursul BNR), nu în USD
            assert mets.get("Valoare tranzacționată (universul urmărit)", "").endswith("lei"), mets.get("Valoare tranzacționată (universul urmărit)")
            # etapa C: tabul Europa (indici, sume în lei, moneda pe rând) și sectoarele SUA (11 ETF-uri SPDR)
            caps_rz = " ".join(str(e.value) for e in at.caption)
            assert "Universul urmărit Europa (79 simboluri, 79 cu date Yahoo)" in caps_rz, "recererea Europei n-a completat simbolurile"
            for lbl in ("STOXX Europe 600", "DAX", "CAC 40", "FTSE 100"):
                assert lbl in mets and mets[lbl] != "N/A", (lbl, mets.get(lbl))
            vals_ron = [str(m.value) for m in at.metric if m.label == "Valoare tranzacționată (universul urmărit)"]
            assert len(vals_ron) == 2 and all(v.endswith("lei") for v in vals_ron), vals_ron   # Europa + Wall Street
            frames_rz = [getattr(d.value, "data", d.value) for d in at.dataframe]
            eu_tops = [f for f in frames_rz if "Monedă" in getattr(f, "columns", []) and "Valoare" in f.columns]
            assert eu_tops, "lipsesc topurile Europa"
            assert all(str(v).endswith("lei") or v == "N/A" for f in eu_tops for v in f["Valoare"]), "valoarea Europa nu e în lei"
            sect = next((f for f in frames_rz if "Față de S&P 500" in getattr(f, "columns", [])), None)
            assert sect is not None and len(sect) == 11, "lipsește tabelul sectoarelor SUA"
            print("Europa, primul top:", eu_tops[0].head(3).values.tolist())
            print("Sectoare SUA:", sect.head(3).values.tolist())
            # etapa D: evenimentele de azi/mâine și știrile despre pozițiile din registru
            md = " ".join(str(e.value) for e in at.markdown)
            # după 05.11 seara: calendarul pe un rând sus, toate știrile în tabul „📰 Știri”
            assert "Calendar macro SUA:" in md, "lipsește rândul cu calendarul"
            assert "Evenimente și știri" not in md, "secțiunea veche de știri e încă sus"
            subs = [str(e.value) for e in at.subheader]
            assert any("Despre acțiunile tale" in x for x in subs), subs
            i_own = next(i for i, x in enumerate(subs) if "Despre acțiunile tale" in x)
            i_ro = next(i for i, x in enumerate(subs) if "Top 5 știri financiare (România)" in x)
            i_us = next(i for i, x in enumerate(subs) if "Top 10 știri Wall Street" in x)
            assert i_own < i_ro < i_us, "ordinea din tabul Știri"
            assert len([x for x in subs if "Top 5 știri financiare (România)" in x]) == 1, "știrile RO apar de două ori"
            assert len(at.tabs) >= 4 and [t.label for t in at.tabs][-4:] == ["🇷🇴 BVB", "🇪🇺 Europa", "🇺🇸 SUA", ":material/newspaper: Știri"], [t.label for t in at.tabs]
            # etapa E: „3 lucruri de știut azi”, sus, din reguli; în smoke există P/L, deci primul rând e portofoliul
            assert "3 lucruri de știut azi" in md, "lipsește „3 lucruri de știut azi”"
            box = next(str(e.value) for e in at.markdown if "<b>1.</b>" in str(e.value))
            assert "<b>3.</b>" in box and "Portofoliul (acțiuni și ETF)" in box and "Piața: cea mai mare mișcare" in box, box
            print("3 lucruri:", box[:600])
            # culorile vechi trec pe tokenurile temei la afișare (ui/theme.py): #21262D → var(--tk-surface-2)
            badges = [str(e.value) for e in at.markdown if "background:var(--tk-surface-2)" in str(e.value)]
            assert badges and "TLV" in badges[0] and "<b>" not in badges[0], "știrile pe poziții: lipsă sau HTML neescapat"
            print("Calendar:", [str(e.value)[:120] for e in at.markdown if "Calendar macro SUA:" in str(e.value)])
        if section == "5. Import Date":
            # foile BVB și GLOBAL ca atare: lipsă = N/A (nu 0), media și mediana BVB, moneda din celulă
            frames = [getattr(d.value, "data", d.value) for d in at.dataframe]
            bvb_t = next((f for f in frames if "P/E TTM" in getattr(f, "columns", [])), None)
            assert bvb_t is not None and list(bvb_t.index)[:2] == ["TLV", "SNP"], "lipsește tabelul BVB transpus"
            assert pd.isna(bvb_t.loc["SNP", "Rentabilitate capital (ROE)"]), "#DIV/0! din BVB a devenit număr"
            glob_t = next((f for f in frames if "Capitalizare (mld.)" in getattr(f, "columns", [])), None)
            assert glob_t is not None and list(glob_t["Companii"]) == ["AAPL", "SAP"], "lipsește tabelul GLOBAL"
            assert list(glob_t["Industrie"]) == ["Tech", "Tech"] and pd.isna(glob_t.at[1, "P/E"]), glob_t
            print("Import Date:", bvb_t.shape, glob_t.shape)
        if section == "3. Portofoliu":
            pos_df = next((d.value for d in at.dataframe if {"Simbol", "Cantitate", "Sursă preț"} <= set(getattr(d.value, "columns", []))), None)
            assert pos_df is not None, "lipsește tabelul pozițiilor deschise"
            qty = dict(zip(pos_df["Simbol"], pos_df["Cantitate"]))
            # registrul fals are 100 + 10 − 30 = 80 TLV.RO; foaia Portofoliu are 367 (doar comparată)
            assert qty.get("TLV.RO") == "80", f"pozițiile nu vin din registrul Tranzactii: {qty}"
            # titlul de stat nu e în foaie: rămâne din registru
            assert qty.get("R9901AE") == "3", f"titlul de stat lipsește din poziții: {qty}"
            # Diversificarea (foile Portofoliu, Preturi_manuale, Cash): secțiunea apare, fără eroare, cu totalul în lei
            assert any("Diversificarea portofoliului" in str(h.value) for h in at.subheader), "lipsește secțiunea Diversificare"
            assert not any("nu a putut fi afișată" in str(w.value) for w in at.warning), "secțiunea Diversificare a căzut"
            div_total = next((m for m in at.metric if m.label == "Valoare totală (RON)" and "Preturi_manuale" in m.proto.help), None)
            assert div_total is not None and str(div_total.value) != "N/A", "Diversificare: totalul lipsește"
            assert {"Clase", "Valută", "Regiuni", "Sectoare", "Concentrare", "Risc", "Brokeri"} <= {t.label for t in at.tabs}
            div_caps = " ".join(str(c.value) for c in at.caption)
            assert "Reconciliere:" in div_caps, "Diversificare: lipsește reconcilierea cu registrul"
            assert any("Diferențe între registru" in str(e.label) for e in at.expander), \
                "Diversificare: lipsește lista de diferențe registru vs foi"
            print("Diversificare:", str(div_total.value), [str(m.value) for m in at.metric if m.label in
                  ("Emitenți efectivi", "Raport de diversificare", "Pariuri independente")])
            ro_m = next((m for m in at.metric if m.label == "Expunere totală la România"), None)
            assert ro_m is not None and str(ro_m.value) != "N/A", "Diversificare: lipsește expunerea la România"
            stress = next((d.value for d in at.dataframe if "Scenariu" in getattr(d.value, "columns", [])), None)
            assert stress is not None and len(stress) == 5, "Diversificare: lipsește tabelul testelor de stres"
            assert {"România", "Stres", "Venituri", "Istoric"} <= {t.label for t in at.tabs}
            assert any(name == "Diversificare_istoric" for name, _ in APPENDED), "instantaneul lunar nu s-a scris"
            print("Diversificare adâncime:", str(ro_m.value), list(stress["Total %"]))
            assert "Simulator" not in {t.label for t in at.tabs}, "tabul Simulator trebuia scos"
            # Portofolii model: încadrarea, tabelul și împărțirea banilor
            assert any("Portofolii model" in str(h.value) for h in at.subheader), "lipsește secțiunea Portofolii model"
            assert not any("Portofolii model” nu a putut" in str(w.value) for w in at.warning), "Portofolii model a căzut"
            assert list(at.selectbox(key="mp_model").options) == ["Al meu", "Dinamic"], "modelele nu vin din foaie"
            fit = next(m for m in at.metric if m.label == "Încadrare în model")
            assert str(fit.value) not in ("N/A", "0,0%"), f"Portofolii model: încadrare {fit.value}"
            assert any("Portofolii model: date de verificat" in str(e.label) for e in at.expander), "modelul invalid nu e semnalat"
            at.number_input(key="mp_new").set_value(20000.0)
            next(b for b in at.button if b.label == "Propune împărțirea").click()
            at.run()
            check(at, "3. Portofoliu, rebalansare pe model")

            def effect():
                t = next((d.value for d in at.dataframe if list(getattr(d.value, "columns", [])) ==
                          ["Indicator", "Înainte", "După"]), None)
                assert t is not None and len(t) == 11, "Rebalansare: lipsește tabelul înainte/după"
                return t.set_index("Indicator")

            eff = effect()
            assert at.number_input(key="mp_amt_Al meu_TVBETETF.RO").value == 20000.0, "propunerea nu a completat câmpul"
            assert eff.loc["Volatilitate, tot portofoliul", "După"] != "N/A", dict(eff["După"])
            assert eff.loc["Cel mai mare sector (din acțiuni)", "După"] == "N/A", "sector calculat fără defalcarea ETF-ului"
            print("Rebalansare:", eff["Înainte"].to_dict(), eff["După"].to_dict())
            # suma schimbată de utilizator: jumătate, apoi peste disponibil
            at.number_input(key="mp_amt_Al meu_TVBETETF.RO").set_value(10000.0)
            next(b for b in at.button if b.label == "Recalculează").click()
            at.run()
            check(at, "3. Portofoliu, sumă schimbată")
            assert effect().loc["Numerar", "După"] != eff.loc["Numerar", "După"], "suma schimbată nu are efect"
            at.number_input(key="mp_amt_Al meu_TVBETETF.RO").set_value(9e9)
            next(b for b in at.button if b.label == "Recalculează").click()
            at.run()
            assert any("disponibili" in str(w.value) for w in at.warning), "suma peste disponibil nu e refuzată"
            at.selectbox(key="mp_model").set_value("Dinamic").run()
            check(at, "3. Portofoliu, alt model")
            y10 = next(m for m in at.metric if m.label == "Randament pe an, 10 ani")
            assert str(y10.value) == "15,2%", f"Dinamic nu a revenit la varianta implicită: {y10.value}"
            # Editarea: fără MODEL_EDIT nu există salvare; cu ea, se rescrie doar modelul ales
            assert not any(b.key == "mp_edit_save" for b in at.button), "salvarea apare fără MODEL_EDIT"
            before = [list(r) for r in SHEETS["Portofolii_model"]]
            assert not at.button(key="mp_edit_discard").disabled, "„Renunță” trebuie să meargă și după un „Aplică” refuzat"
            at.button(key="mp_edit_discard").click().run()
            assert any("Ai revenit la modelul din foaie" in str(i.value) for i in at.info), "„Renunță” fără modificări aplicate"
            at.button(key="mp_edit_default").click().run()
            assert any("chiar cel inițial" in str(i.value) for i in at.info), "revenirea la modelul inițial"
            from analytics import model_portfolio as mpx
            new_model = mpx.model_frame([(mpx.C_US, "SXR8.DE", 57.5), (mpx.C_GOLD, "PPFB.DE", 22.5), (mpx.C_BOND, mpx.BONDS_SYMBOL, 20)])
            at.session_state["mp_edits"] = {"Dinamic": new_model}
            at.run()
            check(at, "3. Portofoliu, model editat în sesiune")
            assert SHEETS["Portofolii_model"] == before, "foaia s-a schimbat fără salvare"
            assert any("modificări nesalvate" in str(c.value) for c in at.caption), "lipsește semnul modificărilor"
            at.secrets["MODEL_EDIT"] = True
            at.run()
            at.button(key="mp_edit_save").click().run()
            check(at, "3. Portofoliu, model salvat")
            assert any("recitit corect" in str(x.value) for x in at.success), [str(w.value) for w in at.warning]
            after = SHEETS["Portofolii_model"]
            assert [r for r in after if r[0] == "Al meu"] == [r for r in before if r[0] == "Al meu"], "alt model atins"
            assert sum(r[0] == "Dinamic" for r in after) == 3, after
            # coloana Data (E): dată adevărată (USER_ENTERED); restul rămâne RAW, ca Sheets să nu reinterpreteze textul
            written = [u for u in UPDATED if u[0] == "Portofolii_model" and u[2] != ""]
            dated = [u for u in written if u[1].startswith("E")]
            assert len(dated) == 3 and all(u[3] == "USER_ENTERED" for u in dated), dated
            assert all(u[3] == "RAW" for u in written if not u[1].startswith("E")), written
            print("Editare model:", [r[:4] for r in after if r[0] == "Dinamic"])
            # costurile pe broker și an: BrokerA 2024 RON, comision de execuție 5 + 3, comision pe dividend 1
            cost_df = next((d.value for d in at.dataframe
                            if {"An", "Monedă", "Comision execuție"} <= set(getattr(d.value, "columns", []))), None)
            assert cost_df is not None, "lipsește tabelul costurilor pe broker și an"
            row = cost_df[(cost_df["An"] == "2024") & (cost_df["Monedă"] == "RON")].iloc[0]
            assert row["Comision execuție"] == "8,00" and row["Comision dividende / cupoane"] == "1,00", dict(row)
            # taburile pe monedă folosesc tot registrul: tabul RON are poziții (nu mesajul de portofoliu gol)
            assert not any("Nu există acțiuni sau ETF-uri deschise" in str(e.value) for e in at.info), "taburile nu primesc pozițiile din registru"
            # Diagnosticul pe monedă vine din TWR-ul registrului: Sharpe are rata fără risc a monedei în „?”
            sharpe_tabs = [m for m in at.metric if m.label == "Sharpe Ratio"]
            print("Sharpe pe taburi:", [str(m.value) for m in sharpe_tabs])
            assert sharpe_tabs and all("Rata fără risc" in m.proto.help for m in sharpe_tabs), "Sharpe fără rata monedei"
            assert any(str(m.value) != "N/A" for m in sharpe_tabs), "Sharpe N/A pe toate taburile"
            # „Detaliu Poziții” din taburi: coloanele în română, cu pondere; ponderile unui tab dau 100%
            detail_dfs = [d.value for d in at.dataframe
                          if {"Cost mediu", "Pondere %"} <= set(getattr(d.value, "columns", []))]
            assert detail_dfs, "lipsește tabelul Detaliu Poziții cu coloanele în română"
            for dd in detail_dfs:
                w = dd.data["Pondere %"] if hasattr(dd, "data") else dd["Pondere %"]
                assert abs(float(w.sum()) - 100.0) < 1e-6 or w.isna().all(), f"ponderile nu dau 100%: {list(w)}"
            # sectoarele: la BVB din harta proprie (Yahoo nu trimite sectorul), cu verdictul marcat „netestat”
            sec_caps = " ".join(str(c.value) for c in at.caption)
            assert "sector din harta proprie BVB: TLV.RO" in sec_caps, "TLV.RO nu primește sectorul din harta BVB"
            assert any("netestat" in str(e.value) for e in list(at.success) + list(at.warning) if "sector" in str(e.value)), \
                "verdictul pe sectoare nu e marcat netestat"
            print("Detaliu Poziții:",[list(dd.data["Simbol"]) if hasattr(dd, "data") else list(dd["Simbol"]) for dd in detail_dfs])
            for rng in ("1Z", "1L", "5A", "Max"):
                at.select_slider[0].set_value(rng).run()
                check(at, f"3. Portofoliu interval {rng}")
            assert any("⏱️ Pagina a rulat complet în" in str(c.value) for c in at.caption), "Portofoliu: lipsește timpul paginii"
            at.button(key="manual_prices_reload").click().run()
            check(at, "3. Portofoliu după reîncărcarea prețurilor manuale")
            at.toggle(key="ledger_curve").set_value(True).run()
            check(at, "3. Portofoliu cu curba reală din registru")
        if section == "4. Piață Globală":
            # starea zilei: cardurile VIX și Fear & Greed (fără rețea → Fear & Greed N/A, fără excepție)
            mets_pg = {m.label: str(m.value) for m in at.metric}
            assert "VIX azi" in mets_pg and mets_pg.get("Fear & Greed (CNN) azi") == "N/A", mets_pg
            # verdictul macro pe piloni: 6 piloni, fiecare cu pondere, scor (sau N/A) și bază; ponderile dau 100
            pil = next((d.value for d in at.dataframe if {"Pilon", "Pondere %", "Scor", "Bază"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert pil is not None, "lipsește tabelul pilonilor verdictului macro"
            pil_df = getattr(pil, "data", pil)
            assert len(pil_df) == 6 and float(pil_df["Pondere %"].sum()) == 100.0, pil_df
            print("Piloni macro:", list(zip(pil_df["Pilon"], pil_df["Scor"])))
            # 06.11: Sinteza AI sus, imediat sub banner, apoi explicația scorului, apoi tabelul pilonilor
            heads = [str(e.value) for e in at.subheader] + [str(e.value) for e in at.markdown]
            md_vals = [str(e.value) for e in at.markdown]
            i_expl = next((i for i, v in enumerate(md_vals) if "Cum s-a ajuns la scorul macro" in v), None)
            i_pil = next((i for i, v in enumerate(md_vals) if "Pilonii verdictului" in v), None)
            assert i_expl is not None and i_pil is not None and i_expl < i_pil, "explicația scorului nu e deasupra pilonilor"
            assert any("Sinteza pe reguli" in h for h in heads), "lipsește Sinteza pe reguli"
            # Faza 5 (D7, 22.12): blocurile pe reguli din Piață globală nu mai poartă eticheta „AI”
            assert any("Ce sectoare conduc" in v for v in md_vals), "lipsește Ce sectoare conduc"
            wrong = [w for w in ("Inteligenței Artificiale", "Analiza AI", "Quant-AI") if any(w in h for h in heads)]
            assert not wrong, f"etichete AI pe blocuri cu reguli: {wrong}"
            expl = md_vals[i_expl + 1]
            print("Explicație scor:", expl)
            assert ("Pornind de la neutru (50)" in expl) or expl.startswith("Fără scor"), expl
            # #154: scorul macro (bannerul și explicația) cu o zecimală, tăiat, ca la celelalte scoruri cu prag
            if not expl.startswith("Fără scor"):
                assert re.search(r"Scorul \d+,\d din 100", expl), expl
                banner = next(str(e.value) for e in at.markdown if "SCOR MACRO" in str(e.value))
                assert re.search(r">\s*\d+,\d\s*</div>", banner), banner[-400:]
            assert not any("VIX 20,0" in str(e.value) for e in at.markdown), "VIX de rezervă 20 încă afișat"
            # calendarul macro FRED: pe răspunsul fals, doar cele 2 publicări urmărite (H.15 nu e urmărită), ordonate
            cal = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Publicare", "Peste"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert cal is not None, "lipsește calendarul macro"
            # deciziile FOMC vin din calendarul Fed (data reală de azi): se scot înainte de comparația cu răspunsul fals
            cal_fomc = cal[cal["Publicare"] == fred_cal.FOMC_LABEL]
            assert len(cal_fomc) == len(fred_cal.fomc_in_window(TODAY.date())), cal
            cal = cal[cal["Publicare"] != fred_cal.FOMC_LABEL]
            # P14: ce lipsește din FRED vine din programele oficiale; NFP și CPI au dată FRED, deci rămân doar din FRED
            cal_off = cal[cal["Sursă"] == fred_cal.SOURCE_OFFICIAL]
            assert not {"Piața muncii (NFP, șomaj)", "Inflația CPI"} & set(cal_off["Publicare"]), cal
            assert any("FRED nu are încă încărcat tot calendarul" in str(e.value) for e in at.caption), "fără nota calendarului incomplet"
            cal = cal[cal["Sursă"] == fred_cal.SOURCE_FRED]
            assert list(cal["Publicare"]) == ["Piața muncii (NFP, șomaj)", "Inflația CPI"] and list(cal["Peste"]) == ["mâine", "7 zile"], cal
            print("Calendar macro:", cal[["Data", "Publicare"]].values.tolist())
            # piețele în care investește: regim tehnic + randament în lei (curs BNR)
            reg = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Trend", "Scor moment"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert reg is not None and len(reg) == 6, "lipsește tabelul regimului piețelor"
            rr = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Randament local", "Randament în lei"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert rr is not None, "lipsește tabelul randamentului în lei"
            print("Regim:", reg[["Piață", "Trend", "Scor moment"]].values.tolist())
            print("Randament în lei:", rr[["Piață", "Randament local", "Efect curs față de leu", "Randament în lei"]].values.tolist())
            bet = rr.set_index("Piață").loc["BET (prin ETF TVBETETF)"]
            # tabelul e text gata formatat (text_frame): 0 → „+0,0%”, lipsă → „N/A”
            assert bet["Efect curs față de leu"] in (0.0, "+0,0%") or bet["Randament local"] in ("N/A",) or pd.isna(bet["Randament local"]), "BET are efect valutar"
            for hz in ("1 lună", "De la 1 ian."):
                at.radio(key="mk_horizon").set_value(hz).run()
                check(at, f"4. Piață Globală orizont {hz}")
                if hz == "1 lună":
                    rr1 = next(getattr(d.value, "data", d.value) for d in at.dataframe if "Randament în lei" in
                               getattr(getattr(d.value, "data", d.value), "columns", [])).set_index("Piață")
                    print("Randament 1 lună:", rr1[["Randament local", "Efect curs față de leu", "Randament în lei"]].to_dict("index"))
                    sp = rr1.loc["S&P 500"]
                    # celulele sunt text „+1,2%” (o zecimală): se citesc înapoi, toleranță din rotunjire (3 × 0,05 pp)
                    _p = lambda t: float(t.replace("%", "").replace(".", "").replace(",", ".").replace("\u2212", "-")) / 100
                    assert abs((1 + _p(sp["Randament local"])) * (1 + _p(sp["Efect curs față de leu"])) - 1
                               - _p(sp["Randament în lei"])) < 2e-3, sp.to_dict()
            # dobânzi și risc de țară: 19 rânduri; lipsa unei serii = rând N/A marcat, nu valoare presupusă
            rt = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Indicator", "Δ 3 luni (pp)", "Sursă"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert rt is not None and len(rt) == 19, "lipsește tabelul dobânzilor"
            fed = rt.set_index("Indicator")["Valoare (%)"]
            assert abs(fed["Dobânda Fed, interval țintă: limita de sus"] - fed["Dobânda Fed, interval țintă: limita de jos"] - 0.25) < 1e-9, fed.head(3).to_dict()
            print("Dobânzi:", rt[["Indicator", "Valoare (%)", "Perioadă", "Sursă"]].values.tolist())
            for _, r_ in rt.iterrows():
                assert pd.isna(r_["Valoare (%)"]) == r_["Sursă"].endswith("indisponibil"), r_.to_dict()
            # lățimea pieței SUA: 2 perechi, diferența = randament A − randament B
            br = next((getattr(d.value, "data", d.value) for d in at.dataframe if "Diferență 12 luni" in
                       getattr(getattr(d.value, "data", d.value), "columns", [])), None)
            assert br is not None and len(br) == 2, "lipsește tabelul lățimii pieței"
            print("Lățime:", br[["Pereche", "Diferență 3 luni", "Detaliu 3 luni"]].values.tolist())
            # prima de risc a acțiunilor: BVB (mediana E/P din foaie − RO 10 ani) și S&P 500 (1/P/E SPY − DGS10)
            erp = next((getattr(d.value, "data", d.value) for d in at.dataframe if "Prima de risc (pp)" in
                        getattr(getattr(d.value, "data", d.value), "columns", [])), None)
            assert erp is not None and list(erp["Piață"]) == ["BVB", "S&P 500"], "lipsește tabelul primei de risc"
            print("Prima de risc:", erp[["Piață", "Randamentul profiturilor (E/P)", "Titluri de stat 10 ani", "Prima de risc (pp)"]].values.tolist())
            # tabelul e text gata formatat (2 zecimale, lipsă = „N/A”, niciodată „None”): toleranță de rotunjire
            assert not erp.isna().any().any(), "celule nule în prima de risc (se afișează „None”)"
            for _, e_ in erp.iterrows():
                ep_, bd_, gp_ = (_ro_num(e_[c]) for c in ("Randamentul profiturilor (E/P)", "Titluri de stat 10 ani", "Prima de risc (pp)"))
                if gp_ is not None:
                    assert abs(ep_ - bd_ - gp_) <= 0.011, e_.to_dict()
            # indicatori macro: interpretarea dobânzilor pe o lună în puncte de bază; ghidul spune că e pe o ședință, netestat
            infos = " ".join(str(e.value) for e in at.info)
            assert ("pb într-o lună" in infos) or ("nu are istoric suficient" in infos), "lipsește interpretarea dobânzilor"
            assert "Semnale pe variația unei singure ședințe" in infos, "ghidul macro nu e marcat pe o ședință / netestat"
            # rotația Nasdaq/Dow pe o lună calendaristică; barometrul refolosește sentimentul de sus (nu rulează FinBERT a doua oară)
            assert any("Trend Rotație (1 lună)" in str(e.value) for e in at.markdown), "rotația nu e pe o lună"
            assert not any("Barometrul de sentiment se actualizează" in str(e.value) for e in at.info), "barometrul a căzut pe excepție"
            # alinierea (09.12.2026): în TOATE tabelele paginii, fiecare coloană are alinierea setată; prima e la stânga
            import json as _json_al
            n_tab = 0
            for d_ in at.dataframe:
                cfg_ = _json_al.loads(d_.proto.columns or "{}")
                df_ = getattr(d_.value, "data", d_.value)
                cols_ = [str(c) for c in getattr(df_, "columns", [])]
                missing_ = [c for c in cols_ if "alignment" not in cfg_.get(c, {})]
                assert not missing_, f"tabel fără aliniere pe coloanele {missing_} (primele coloane: {cols_[:3]})"
                assert cfg_[cols_[0]]["alignment"] == "left", (cols_[0], cfg_[cols_[0]])
                n_tab += 1
            print(f"Piață globală: {n_tab} tabele, toate cu alinierea setată")
            # legături între piețe (08.12.2026, §1): 4 carduri cu valori, tabelul de corelații cu N, fără erori de date
            assert any("Legături între piețe" in str(h.value) for h in at.subheader), "lipsește blocul Legături între piețe"
            xa_m = {m.label: str(m.value) for m in at.metric if m.label in (
                "Dobânda reală 10 ani", "Inflația așteptată 5y5y", "Aur (USD/uncie)", "Nasdaq Composite", "S&P 500")}
            print("Legături, carduri:", xa_m)
            assert len(xa_m) == 5 and all(v != "N/A" for v in xa_m.values()), xa_m
            xa_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Aur: corelație", "Nasdaq: N", "S&P 500: N"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xa_t is not None and list(xa_t["Perioada"]) == ["2007–2021", "2022–azi", "Tot eșantionul"], xa_t
            print("Legături, corelații:", xa_t.values.tolist())
            _xa_aligned(at, ["Aur: corelație", "Nasdaq: N"])
            assert not any("DFII10" in str(e.value) and "Fără date" in str(e.value) for e in at.warning), "DFII10 lipsă în smoke"
            # §2 dolarul: cardurile cu valori, USD/RON = EUR/RON ÷ EUR/USD (BCE), tabelul EEM și USD/RON pe 3 perioade
            at.radio(key="xa_choice").set_value("Dolarul → piețe emergente și leu").run()
            check(at, "4. Piață Globală legături dolar")
            xd_m = {m.label: str(m.value) for m in at.metric if m.label in (
                "Dolarul larg (Fed)", "EEM (USD)", "USD/RON (BCE)", "USD/RON pe 12 luni")}
            print("Legături dolar, carduri:", xd_m)
            assert len(xd_m) == 4 and all(v != "N/A" for v in xd_m.values()), xd_m
            xd_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"EEM: corelație", "USD/RON: N"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xd_t is not None and list(xd_t["Perioada"]) == ["2006–2019", "2020–azi", "Tot eșantionul"], xd_t
            print("Legături dolar, corelații:", xd_t.values.tolist())
            _xa_aligned(at, ["EEM: corelație", "USD/RON: N"])
            assert any("Pentru pozițiile tale din SUA" in str(e.value) for e in at.markdown), "lipsește rândul USD/RON 3/12 luni"
            assert not any("BCE EXR" in str(e.value) for e in at.warning), "cursurile BCE lipsă în smoke"
            # §3 NFCI: 4 carduri cu valori, tabelul cu 5 serii și percentila, fără erori FRED pe sub-indici
            at.radio(key="xa_choice").set_value("Condițiile financiare (NFCI)").run()
            check(at, "4. Piață Globală legături NFCI")
            xn_m = {m.label: str(m.value) for m in at.metric if m.label in (
                "NFCI", "NFCI ajustat (ANFCI)", "NFCI: percentila pe istoric", "Săptămâni peste 0 în ultimul an")}
            print("Legături NFCI, carduri:", xn_m)
            assert len(xn_m) == 4 and all(v != "N/A" for v in xn_m.values()), xn_m
            xn_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Serie", "Percentila pe istoric"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xn_t is not None and len(xn_t) == 5 and "N/A" not in list(xn_t["Ultima"]), xn_t
            _xa_aligned(at, ["Serie", "Percentila pe istoric"])
            xn_c = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"S&P 500: corelație", "S&P 500: N"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xn_c is not None and list(xn_c["Perioada"]) == ["1971–1999", "2000–2019", "2020–azi", "Tot eșantionul"], xn_c
            _xa_aligned(at, ["S&P 500: corelație", "S&P 500: N"])
            print("Legături NFCI față de S&P 500:", xn_c.values.tolist())
            assert not any("FRED NFCI" in str(e.value) or "FRED ANFCI" in str(e.value) for e in at.warning), "NFCI lipsă în smoke"
            # §4 cupru/aur: 4 carduri cu valori, tabelul cu 3 perioade, fără erori Yahoo / FRED
            at.radio(key="xa_choice").set_value("Cupru/aur → randamentul pe 10 ani").run()
            check(at, "4. Piață Globală legături cupru/aur")
            xc_m = {m.label: str(m.value) for m in at.metric if m.label in (
                "Cupru (USD/livră)", "Aur (USD/uncie)", "Cupru/aur × 1.000", "Randament 10 ani SUA")}
            print("Legături cupru/aur, carduri:", xc_m)
            assert len(xc_m) == 4 and all(v != "N/A" for v in xc_m.values()), xc_m
            xc_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Cupru/aur: corelație", "Cupru/aur: N"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xc_t is not None and list(xc_t["Perioada"]) == ["2000–2021", "2022–azi", "Tot eșantionul"], xc_t
            print("Legături cupru/aur, corelații:", xc_t.values.tolist())
            _xa_aligned(at, ["Cupru/aur: corelație", "Cupru/aur: N"])
            # §5 spread-ul de credit: 4 carduri cu valori, tabelul cu 4 perioade, aliniat, fără erori FRED pe BAA10Y
            at.radio(key="xa_choice").set_value("Spread-ul de credit → S&P 500").run()
            check(at, "4. Piață Globală legături credit")
            xr_m = {m.label: str(m.value) for m in at.metric if m.label in (
                "Spread Baa − 10 ani (proxy)", "Spread high yield (ICE)", "Baa − 10 ani: percentila pe istoric")}
            xr_m["S&P 500"] = next((str(m.value) for m in at.metric if m.label == "S&P 500"), "lipsă")
            print("Legături credit, carduri:", xr_m)
            assert len(xr_m) == 4 and all(v not in ("N/A", "lipsă") for v in xr_m.values()), xr_m
            xr_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"S&P 500: corelație", "S&P 500: N"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xr_t is not None and list(xr_t["Perioada"]) == ["1986–2007", "2008–2019", "2020–azi", "Tot eșantionul"], xr_t
            _xa_aligned(at, ["S&P 500: corelație", "S&P 500: N"])
            print("Legături credit, corelații:", xr_t.values.tolist())
            assert not any("FRED BAA10Y" in str(e.value) for e in at.warning), "BAA10Y lipsă în smoke"
            # §6 petrol: 4 carduri cu valori, tabelul cu 3 perechi și 4 perioade, aliniat
            at.radio(key="xa_choice").set_value("Petrol Brent → inflație, S&P 500 și Petrom").run()
            check(at, "4. Piață Globală legături petrol")
            xo_m = {m.label: str(m.value) for m in at.metric if m.label in (
                "Brent spot (USD/baril)", "Inflația așteptată 5 ani", "OMV Petrom (lei, ajustat)")}
            print("Legături petrol, carduri:", xo_m)
            assert len(xo_m) == 3 and all(v != "N/A" for v in xo_m.values()), xo_m
            xo_t = next((getattr(d.value, "data", d.value) for d in at.dataframe if {"Inflația așteptată: corelație", "OMV Petrom: N"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert xo_t is not None and list(xo_t["Perioada"]) == ["1988–2007", "2008–2019", "2020–azi", "Tot eșantionul"], xo_t
            _xa_aligned(at, ["Inflația așteptată: corelație", "S&P 500: N", "OMV Petrom: N"])
            print("Legături petrol, corelații:", xo_t.values.tolist())
            at.radio(key="xa_choice").set_value("Dobânda reală → aur, Nasdaq și S&P 500").run()
            # harta sectoarelor: implicit pe o lună; și pe „Azi”
            assert any("Liderii lunii" in str(e.value) for e in at.markdown), "harta sectoarelor nu e pe o lună implicit"

            def _sec_box(prag):          # P7: eticheta din ciclice − defensive, cu calculul și pragul orizontului
                box = [str(e.value) for e in at.markdown if "(prag ±" in str(e.value)]
                assert len(box) == 1 and f"(prag ±{prag} pp)" in box[0] and "ciclice" in box[0], box
                print("Harta sectoarelor:", re.sub("<[^>]+>", " ", box[0]).strip())
            _sec_box("0,8")
            at.radio(key="sec_heat_hz").set_value("Azi").run()
            check(at, "4. Piață Globală harta sectoarelor azi")
            assert any("Liderii zilei" in str(e.value) for e in at.markdown), "harta sectoarelor pe azi"
            _sec_box("0,2")
            at.radio(key="sec_heat_hz").set_value("1 lună").run()
            # sinteza AI: fără zerouri inventate, nota „netestate” la final
            md_all = " ".join(str(e.value) for e in at.markdown)
            assert "Reguli orientative, netestate; mărfurile și dolarul pe o lună" in md_all, "sinteza macro fără nota de bază"
            assert "POLITICA FED: Dobânda menținută. Intervalul țintă" in md_all, "Sinteza: dobânda Fed nu vine din intervalul țintă"
            # stresul pieței: VIX/VIX3M și spread-urile de credit, cu valori (nu N/A) pe datele false
            stress_m = {m.label: str(m.value) for m in at.metric if m.label in ("VIX / VIX3M", "Spread high yield SUA", "Spread investment grade SUA")}
            print("Stres:", stress_m)
            assert len(stress_m) == 3 and all(v != "N/A" for v in stress_m.values()), stress_m
            # cursul valutar față de leu: BNR + live; anul trecut lipsește → 1 an / de la 1 ian. N/A, cu nota
            fx = next((d.value for d in at.dataframe if {"Curs BNR", "Live (Yahoo)", "1 an %"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))), None)
            assert fx is not None, "lipsește tabelul cursului valutar"
            fx_df = getattr(fx, "data", fx).set_index("Valută")
            print("Curs BNR:", fx_df[["Curs BNR", "Zi %", "1 lună %", "1 an %"]].head(3).to_dict("index"))
            assert not fx_df.isna().any().any(), "celule nule în cursul valutar (se afișează „None”)"
            assert abs(_ro_num(fx_df.loc["Euro", "Curs BNR"]) - 5.02) < 1e-9, fx_df.loc["Euro"]
            assert fx_df.loc["Euro", "1 an %"] == "N/A", "1 an fără istoric trebuie N/A"
            assert fx_df.loc["Liră sterlină", "Curs BNR"] == "N/A", "valută absentă la BNR trebuie N/A"
            assert any(f"nbrfxrates{TODAY.year - 1}.xml" in str(c.value) for c in at.caption), "lipsește nota fișierului BNR necitit"
            # tabelele vechi în bloc (09.11): indici și mărfuri dintr-o cerere, cu data pe rând; topurile din datele Rezumatului
            qts = [getattr(d.value, "data", d.value) for d in at.dataframe if {"Instrument", "Simbol", "Variație %", "Data"} <= set(
                getattr(getattr(d.value, "data", d.value), "columns", []))]
            assert len(qts) == 2 and [len(q) for q in qts] == [6, 6], [len(q) for q in qts]
            assert not any(q.isna().any().any() for q in qts), "celule nule în indici / mărfuri (se afișează „None”)"
            print("Indici:", qts[0][["Simbol", "Preț", "Variație %", "Data"]].values.tolist())
            # 24.12.2026: variația mărfurilor e pe contractul activ, nu pe simbolul continuu
            com = qts[1].set_index("Simbol")
            want = fake_download(["BZH27.NYM"], period="1mo")["Close"]["BZH27.NYM"].pct_change().iloc[-1] * 100
            assert abs(_ro_num(com.loc["BZ=F", "Variație %"].rstrip("%")) - want) < 0.011, (com.loc["BZ=F"].tolist(), want)
            assert com.loc["NG=F", "Variație %"] == "N/A" and com.loc["NG=F", "Preț"] != "N/A", com.loc["NG=F"].tolist()
            tops = [getattr(d.value, "data", d.value) for d in at.dataframe if list(getattr(getattr(d.value, "data", d.value), "columns", []))
                    == ["Instrument", "Preț", "Monedă", "Variație %"]]
            assert len(tops) >= 2, f"topurile SUA / Europa lipsesc ({len(tops)} tabele)"
            for tp in tops:
                pcts = [_ro_num(v.rstrip("%")) for v in tp["Variație %"]]
                assert all(x > 0 for x in pcts) or all(x < 0 for x in pcts), tp["Variație %"].tolist()
                assert len(tp) <= 10
            print("Top Piață Globală:", tops[0].head(3).values.tolist())
            assert sum("Ședința:" in str(c.value) for c in at.caption) == 2, "lipsește ședința topurilor"
            assert any("⏱️ Pagina a rulat complet în" in str(c.value) for c in at.caption), "lipsește timpul paginii"
        if section == "7. Scanner Volum":
            at.button[0].click().run()
            check(at, "7. Scanner Volum (după scanare)")
            sc = next((getattr(d.value, "data", d.value) for d in at.dataframe if "RVOL" in
                       getattr(getattr(d.value, "data", d.value), "columns", [])), None)
            msgs = [str(e.value) for e in list(at.success) + list(at.info) + list(at.warning)]
            print("Scanner:", msgs[-1:] if sc is None else sc.head(3).values.tolist())
            assert sc is not None or any("Nicio acțiune" in m for m in msgs), f"Scanner fără rezultat: {msgs}"
            if sc is not None:
                assert {"Ședința", "Monedă", "Volum", "Valoare"} <= set(sc.columns), list(sc.columns)
                assert not sc["Monedă"].isna().any(), "Scanner: monedă lipsă"
                assert set(sc["Anomalie model (nevalidat)"]) <= {"da", "-", "N/A"}, set(sc["Anomalie model (nevalidat)"])
        if section == "8. Watchlist":
            wt = next((getattr(d.value, "data", d.value) for d in at.dataframe if "Simbol" in
                       getattr(getattr(d.value, "data", d.value), "columns", [])), None)
            assert wt is not None, "Watchlist: lipsește tabelul"
            print("Watchlist:", wt.drop(columns=[c for c in wt.columns if c.startswith("_")]).values.tolist())
            assert set(wt["Simbol"]) == {"MSFT", "TLV.RO", "EGLN.L", "SNP.RO"}, list(wt["Simbol"])
            assert wt["Ultimul preț"].notna().all(), "Watchlist: preț lipsă la simboluri cu date"
            assert wt.set_index("Simbol")["Monedă"].to_dict() == {"MSFT": "USD", "TLV.RO": "RON", "EGLN.L": "EUR", "SNP.RO": "RON"}, wt["Monedă"].tolist()
            assert not any("În pence (GBp)" in str(c.value) for c in at.caption), "nota despre pence la un rând în EUR"
            assert all(len(d) >= 10 and d[2] == "." for d in wt["Data prețului"]), wt["Data prețului"].tolist()
            assert wt.set_index("Simbol")["Data țintei"].to_dict() == {"MSFT": "01.10.2026", "TLV.RO": "N/A", "EGLN.L": "N/A", "SNP.RO": "N/A"}, wt["Data țintei"].tolist()
            assert set(wt["Status"]) <= {"✅ La/sub țintă", "🟡 Aproape (<5%)", "⏳ Peste țintă", "Fără preț", "Fără țintă"}
            assert wt.loc[wt["Simbol"] == "TLV.RO", "Preț Țintă 🎯"].iloc[0] == 25.5, "ținta „25,5” citită greșit"
            # Moment automat (BVB cu etichetă testată, restul TREND … descriptiv, ca în Analiză); scorul fundamental doar la buton
            mom = wt.set_index("Simbol")["Moment"].to_dict()
            assert all(re.fullmatch(r"(FAVORABIL|NEUTRU|NEFAVORABIL) \d+,\d", mom[s]) for s in ("TLV.RO", "SNP.RO")), mom
            assert all(re.fullmatch(r"TREND (POZITIV|NECLAR|NEGATIV) \d+,\d", mom[s]) for s in ("MSFT", "EGLN.L")), mom
            assert set(wt["Scor fundamental"]) == {"—"}, wt["Scor fundamental"].tolist()
            next(b for b in at.button if b.label == "📊 Calculează scorurile fundamentale").click().run()
            check(at, "8. Watchlist (scoruri fundamentale)")
            wt = next(getattr(d.value, "data", d.value) for d in at.dataframe if "Simbol" in
                      getattr(getattr(d.value, "data", d.value), "columns", []))
            fsc = wt.set_index("Simbol")["Scor fundamental"].to_dict()
            print("Watchlist, scor fundamental:", fsc)
            assert fsc["TLV.RO"] == "N/A (bancă)", fsc       # TLV are șablon de bancă în fișierele simulate
            assert re.fullmatch(r"(FAVORABIL|NEUTRU|NEFAVORABIL|FĂRĂ TREAPTĂ) \d+", fsc["SNP.RO"]), fsc
            assert all(re.fullmatch(r"PROFIL (SOLID|MEDIU|SLAB|INCOMPLET) \d+,\d · descriptiv|N/A.*", fsc[s]) for s in ("MSFT", "EGLN.L")), fsc
            assert "—" not in fsc.values(), fsc
            assert any("calculate între" in str(c.value) for c in at.caption), "lipsește ora calculului scorurilor"
            # adăugarea unui simbol existent (cu litere mici și spații) e refuzată, cu mesaj
            next(t for t in at.text_input if t.label.startswith("Simbol (ex: TSLA)")).set_value(" msft ")
            next(n for n in at.number_input if n.label.startswith("Preț Țintă")).set_value(280.0)
            next(b for b in at.button if b.label == "Adaugă în Listă").click().run()
            check(at, "8. Watchlist (adăugare duplicat)")
            warns = [str(w.value) for w in at.warning]
            assert any("MSFT e deja în watchlist" in w for w in warns), warns
            # simbol fără preț nici cu .RO: refuzat; „bvbonly” → găsit ca BVBONLY.RO
            next(t for t in at.text_input if t.label.startswith("Simbol (ex: TSLA)")).set_value("nodata")
            next(b for b in at.button if b.label == "Adaugă în Listă").click().run()
            warns = [str(w.value) for w in at.warning]
            assert any("NODATA: Yahoo nu are preț pentru NODATA, nici pentru NODATA.RO" in w for w in warns), warns
            next(t for t in at.text_input if t.label.startswith("Simbol (ex: TSLA)")).set_value("bvbonly")
            next(b for b in at.button if b.label == "Adaugă în Listă").click().run()
            check(at, "8. Watchlist (adăugare cu .RO)")
            oks = [str(s.value) for s in at.success]
            assert any("Adăugat BVBONLY.RO la ținta 280 RON (scris BVBONLY; găsit ca BVBONLY.RO)" in s for s in oks), oks
            name, row = APPENDED[-1]   # în ordinea antetului; data de azi (ora României) în coloana Date
            assert name == "watchlist" and row[:3] == ["BVBONLY.RO", 280.0, ""] and len(row) == 4 and row[3][:2] == "20", APPENDED[-1:]
            # ștergerea: mesajul de confirmare apare după rerun
            next(b for b in at.button if b.label == "Șterge").click().run()
            check(at, "8. Watchlist (ștergere)")
            oks = [str(s.value) for s in at.success]
            assert any(s.startswith("Șters ") for s in oks), oks

    radio().set_value("10. Idei și Strategii").run()
    check(at, "10. Idei și Strategii")
    subs = [str(h.value) for h in at.subheader]
    for want in ("A. Trend pe clase de active", "C. Regiuni (în USD; ordinea e aceeași în lei)", "🌡️ Episoade de stres (VIX / VIX3M)"):
        assert want in subs, f"Idei: lipsește subtitlul {want}: {subs}"
    at.number_input(key="ideas_capital").set_value(200000.0).run()
    check(at, "10. Idei (capital)")
    at.button(key="ideas_scan_stocks_btn").click().run()
    check(at, "10. Idei (acțiuni)")
    # Datele sintetice au Piotroski 2/9 și datorie netă / EBITDA 5,3: toate acțiunile sunt excluse (calea de excludere).
    # Cu filtrul de calitate neutralizat temporar rulează și fișa unei acțiuni (catalizatori, știri, steagul de rezultate).
    from analytics import ideas as ideas_mod
    real_filter = ideas_mod.quality_filter
    ideas_mod.quality_filter = lambda *a: {**real_filter(*a), "excluded": False}
    at.run()
    check(at, "10. Idei (fișe acțiuni)")
    ideas_mod.quality_filter = real_filter
    stock_cards = [str(e.label) for e in at.expander if "Acțiuni cu catalizator" in str(e.label)]
    assert stock_cards, "Idei: nicio fișă de acțiune cu filtrul de calitate neutralizat"
    assert any("rezultate trimestriale peste 6 zile" in str(m.value) for m in at.markdown), "Idei: lipsește steagul de rezultate"
    print(f"Idei, fișe acțiuni: {len(stock_cards)}, de ex. {stock_cards[0]}")
    tech = " ".join(str(m.value) for m in at.markdown if "momentum 12-1" in str(m.value) and "moment " in str(m.value))
    assert re.search(r"\(TREND (POZITIV|NECLAR|NEGATIV)\)", tech) and "FĂRĂ VERDICT" not in tech, f"Idei: momentul SUA fără TREND: {tech[:300]}"
    at.button(key="ideas_bvb_btn").click().run()
    check(at, "10. Idei (BVB)")
    saves = [b for b in at.button if b.label == "📓 Salvează în jurnal"]
    print(f"Idei: {len(saves)} fișe; expandere: {len(at.expander)}")
    assert saves, "Idei: nicio fișă de idee pe datele sintetice"
    dims = [str(m.value) for m in at.markdown if "Dimensionare (risc 1%)" in str(m.value)]
    assert dims and any(" × " in d for d in dims), f"Idei: dimensionarea lipsește: {dims[:3]}"
    saves[0].click().run()
    check(at, "10. Idei (salvare în jurnal)")
    journal = [r for name, r in APPENDED if name == "Idei_jurnal"]
    assert len(journal) == 2 and journal[0][0] == "Date", f"Idei: jurnalul nu a fost creat corect: {journal}"
    print("Idei, rând în jurnal:", journal[1])
    assert any("Salvată în Idei_jurnal" in str(s.value) for s in at.success), [str(s.value) for s in at.success]
    jt = next((d.value for d in at.dataframe if "Strategie" in getattr(d.value, "columns", []) and "Exces" in getattr(d.value, "columns", [])), None)
    assert jt is not None and len(jt) == 1, "Idei: tabelul jurnalului lipsește după salvare"
    sv = next(b for b in at.button if b.label == "📓 Salvează în jurnal" and b.key == saves[0].key)
    sv.click().run()
    check(at, "10. Idei (salvare dublă)")
    assert len([r for name, r in APPENDED if name == "Idei_jurnal"]) == 2, "Idei: a doua salvare în aceeași zi a scris"

    at.button(key="radar_btn").click().run()
    check(at, "10. Idei (radar evenimente)")
    radar = [str(e.label) for e in at.expander if "Nvidia (NVDA)" in str(e.label)]
    assert radar, f"Radar: lipsește evenimentul Nvidia: {[str(e.label) for e in at.expander][-8:]}"
    ben = next((d.value for d in at.dataframe if "Grup" in getattr(d.value, "columns", [])), None)
    assert ben is not None and {"AMD", "AVGO", "INTC"} <= set(ben["Simbol"]), "Radar: lipsesc beneficiarii AMD/AVGO/INTC"
    ev_rows = [r for name, r in APPENDED if name == "Evenimente_jurnal"]
    assert ev_rows and ev_rows[0][0] == "Data" and any(r[2] == "NVDA" and r[3] == "afectat" for r in ev_rows), ev_rows[:3]
    n_before = len(ev_rows)
    at.button(key="radar_btn").click().run()
    check(at, "10. Idei (radar, a doua scanare)")
    assert len([r for name, r in APPENDED if name == "Evenimente_jurnal"]) == n_before, "Radar: rânduri duble în jurnal"
    print(f"Radar: {radar[0]}; rânduri în Evenimente_jurnal: {n_before - 1}")

    radio().set_value("11. Fonduri de Pensii").run()
    check(at, "11. Fonduri de pensii")
    assert [t.label for t in at.tabs][:2] == [":material/domain: Pe companie", ":material/public: Pe piață"], [t.label for t in at.tabs]
    ft = next((d.value for d in at.dataframe if "Etichetă" in getattr(d.value, "columns", [])), None)
    assert ft is not None and list(ft["Fond"]) == ["NN", "Vital"] and list(ft["Etichetă"]) == ["intrare", "nou"], ft
    mk = next((d.value for d in at.dataframe if "Flux net (lei)" in getattr(d.value, "columns", [])), None)
    assert mk is not None and list(mk["Simbol"]) == ["TLV"], mk
    print("Pilon II, tabel pe fonduri:", ft[["Fond", "Acțiuni", "Etichetă"]].to_dict("records"))

    radio().set_value("12. Fonduri SUA").run()
    check(at, "12. Fonduri SUA")
    assert [t.label for t in at.tabs][:4] == [":material/list: Prezentare", ":material/account_balance: Fond",
                                              ":material/groups: Consens", ":material/person_search: Cine deține"]
    assert "1350694" not in SEC_CALLS, "Fonduri SUA: un fond Larg (Bridgewater) a fost descărcat automat"
    ov = next(d.value for d in at.dataframe if "Top deținere" in getattr(d.value, "columns", []))
    assert len(ov) == 20 and "AAPL" in str(ov.iloc[0]["Top deținere"]), ov.head(3)
    cmap_rows = [r for name, r in APPENDED if name == "CUSIP_map"]
    assert sorted(r[1] for r in cmap_rows if r[0] != "CUSIP") == ["AAPL", "GOOG", "GOOGL"], cmap_rows
    cons = next(d.value for d in at.dataframe if "Convingere" in getattr(d.value, "columns", [])
                and "Fonduri" in getattr(d.value, "columns", []))
    assert "GOOG/GOOGL" in set(cons["Simbol"]), cons.head()      # clasele adunate pe emitent
    held = [str(d.value) for d in at.dataframe if "Pondere %" in getattr(d.value, "columns", [])]
    assert held, "Fonduri SUA: lipsește tabelul de dețineri"
    at.selectbox(key="sec_fund_pick").set_value("1350694").run()
    check(at, "12. Fonduri SUA (fond Larg nedescărcat)")
    at.button(key="sec_load_1350694").click().run()
    check(at, "12. Fonduri SUA (fond Larg încărcat)")
    assert "1350694" in SEC_CALLS
    at.text_input(key="sec_who_sym").set_value("GOOG").run()
    check(at, "12. Fonduri SUA (cine deține GOOG)")
    print(f"Fonduri SUA: {len(set(SEC_CALLS))} administratori încărcați; harta CUSIP: {len(cmap_rows)} rânduri scrise")
    with_sig = [d.value for d in at.dataframe if "Ieșiri" in getattr(d.value, "columns", [])]
    assert with_sig, "Fonduri SUA: lipsește tabelul „Deținerile mele”"

    radio().set_value("2. Analiză Companie").run()          # sesiunea e încărcată → cardul 13F se afișează direct
    check(at, "2. Companie AAPL (card Fonduri SUA)")
    assert any("Fonduri SUA (13F)" in str(h.value) for h in at.subheader), "lipsește cardul Fonduri SUA la AAPL"
    m13 = [m for m in at.metric if m.label == "Dețin (concentrați)"]
    assert m13 and m13[0].value.endswith("din 14"), [(m.label, m.value) for m in at.metric][-6:]
    radio().set_value("3. Portofoliu").run()
    check(at, "3. Portofoliu (semnale SEC)")
    assert any("Semnale SEC" in str(e.label) for e in at.expander), "lipsește expanderul Semnale SEC în Portofoliu"
    print(f"Card 13F AAPL: {m13[0].value}")

    radio().set_value("9. Glosar Economic").run()
    check(at, "9. Glosar Economic")
    assert len(at.expander) >= 20, len(at.expander)
    at.text_input(key="glosar_cautare").set_value("aur").run()
    check(at, "9. Glosar Economic (căutare „aur”)")
    assert 0 < len(at.expander) < 20, len(at.expander)

    # Etapa 6, Faza 3b: fără LLM_URL / LLM_MODEL pagina nu are caseta; cu ele, pe un Ollama fals, are și răspunsul
    import json as _json
    import tempfile
    llm_labels = lambda t: [b.label for b in t.button if b.key == "llm_market_btn"]
    radio().set_value("4. Piață Globală").run()
    assert not llm_labels(at) and not any("LLM" in str(e.value) for e in at.subheader), "caseta LLM apare fără chei"

    _get_prev, _post_prev, posts = requests.get, requests.post, []

    def _get_llm(url, *a, **k):
        if url.endswith("/api/tags"):
            return types.SimpleNamespace(status_code=200, json=lambda: {"models": [{"name": "fals:1"}]})
        return _get_prev(url, *a, **k)

    def _post_llm(url, json=None, **k):
        posts.append(json)
        user = json["messages"][1]["content"]
        if "texte" in json["format"]["properties"]:      # corectura limbii: textele se întorc neschimbate
            return types.SimpleNamespace(status_code=200, json=lambda: {
                "model": "fals:1", "message": {"content": user}, "eval_count": 5, "eval_duration": 10**8})
        if "eticheta" in json["format"]["properties"]["verdict"]["properties"]:      # analiza companiei
            price = re.search(r"^companie\.pret = (.+)$", user, re.M).group(1)
            ans = {"pe_scurt": f"Prețul e {price}.", "contradictii": [], "cauze": [], "de_urmarit": ["Marja netă."], "pozitia": "Un text.", "criterii": "Un text.",
                   "teme": [{"tema": "Evaluarea", "ce_vedem": f"Prețul e {price}, nu 987,65.", "ce_inseamna": "Ceva.",
                             "ce_ar_infirma": "Altceva.", "fapte": ["companie.pret"]}],
                   "scenarii": [{"nume": n_, "conditii": "c", "consecinte": "d"} for n_ in ("de bază", "favorabil", "nefavorabil")],
                   "verdict": {"argumente_pro": ["p"], "argument_contra": "c", "ce_ar_schimba": "s", "incredere": "medie",
                               "eticheta": json["format"]["properties"]["verdict"]["properties"]["eticheta"]["enum"][1],
                               "motivare": "m", "pret": "scump", "moment_intrare": "t", "termen_lung": "l"}}
            return types.SimpleNamespace(status_code=200, json=lambda: {
                "model": "fals:1", "message": {"content": _json.dumps(ans)}, "eval_count": 5, "eval_duration": 10**8})
        score = re.search(r"^macro\.scor = (.+)$", user, re.M).group(1)
        title = re.search(r"^T1 = (.+)$", user, re.M).group(1)
        ans = {"pe_scurt": f"Scorul macro este {score}.", "regim": "Un regim.", "contradictii": [], "de_urmarit": [],
               "teme": [{"tema": "Scor", "ce_vedem": f"Scorul e {score}, nu 987,65.", "ce_inseamna": "Ceva.",
                         "ce_ar_infirma": "Altceva.", "fapte": ["macro.scor"]}],
               "scenarii": [{"nume": n_, "conditii": "c", "consecinte": "d"} for n_ in ("de bază", "favorabil", "nefavorabil")],
               "consecinte": [{"activ": "Aur", "text": "t"}], "portofoliu": "Un text.",
               "cauze": [{"text": "O cauză.", "titlu": title}],
               "verdict": {"postura": "echilibrat", "incredere": "medie", "motivare": "m", "argumente_pro": ["p"],
                           "argument_contra": "c", "ce_ar_schimba": "s", "pret": "scump", "termen_lung": "t"}}
        return types.SimpleNamespace(status_code=200, json=lambda: {
            "model": "fals:1", "message": {"content": _json.dumps(ans)}, "eval_count": 5, "eval_duration": 10**8})
    requests.get, requests.post = _get_llm, _post_llm
    with tempfile.TemporaryDirectory() as snap_dir:
        at2 = AppTest.from_file(os.path.join(APP_DIR, "app.py"), default_timeout=300)
        for k_, v_ in {"gcp_service_account": {"type": "service_account"}, "FRED_API_KEY": FAKE_FRED_KEY,
                       "sec_user_agent": "Terminal Investitii test@exemplu.ro", "LLM_URL": "http://127.0.0.1:11434",
                       "LLM_MODEL": "fals:1", "LLM_SNAPSHOT_DIR": snap_dir}.items():
            at2.secrets[k_] = v_
        at2.run()
        at2.sidebar.radio[0].set_value("4. Piață Globală").run()
        check(at2, "4. Piață Globală cu LLM, înainte de generare")
        assert llm_labels(at2) == ["Generează"] and not posts, "modelul nu se cheamă fără buton"
        for want in (1, 2):                      # a doua apăsare: eticheta butonului s-a schimbat între timp
            at2.button(key="llm_market_btn").click().run()
            check(at2, f"4. Piață Globală cu LLM, generarea {want}")
            assert len(posts) == 2 * want, (want, len(posts))        # analiza + corectura limbii
            assert posts[-2]["think"] is True and posts[-1]["think"] is False
        box_html = [str(e.value) for e in at2.markdown if 'class="llm-answer"' in str(e.value)]
        assert len(box_html) == 6 and "ECHILIBRAT" in box_html[0], box_html
        assert "<mark>987,65</mark>" in "".join(box_html) and "Titlul original:" in "".join(box_html), box_html
        files = [f for f in os.listdir(snap_dir) if f.endswith(".json")]
        assert files, "instantaneul nu s-a salvat"
        rec = _json.load(open(os.path.join(snap_dir, files[0]), encoding="utf-8"))
        secs = rec["instantaneu"]["sectiuni"]
        from analytics.market_page import ORDER
        on_request = {"sanse", "portofoliu", "variatii_13s", "legaturi", "relatii", "repere"}
        assert set(ORDER) | on_request == set(secs), f"secțiuni diferite în instantaneu: {(set(ORDER) | on_request) ^ set(secs)}"
        for s_ in ("sanse", "portofoliu", "variatii_13s", "legaturi", "relatii", "luna", "sectoare_toate"):
            print(f"  {s_}: {secs[s_]['valori']}")
        print(f"LLM fals: {len(secs)} secțiuni, {sum(len(x['valori']) for x in secs.values())} fapte, "
              f"{len(posts[0]['messages'][0]['content']) + len(posts[0]['messages'][1]['content'])} caractere; {rec['insigna']}")
        at2.radio(key="mk_horizon").set_value("1 lună").run()
        assert any("Datele paginii s-au schimbat" in str(c.value) for c in at2.caption), "lipsește nota de date schimbate"
        assert len(posts) == 4, "schimbarea orizontului a chemat modelul"

        # Pasul B (31.12.2026): caseta din Analiză companie, pe SUA, BVB cu fișier, BVB bancă și UE; ETF-ul nu o are
        from analytics.company_page import MARKS_ID, POSITION_ID, RULES_ID, SIGNALS_ID
        at2.sidebar.radio[0].set_value("2. Analiză Companie").run()
        for sym_ in ("AAPL", "SNP.RO", "TLV.RO", "SAP.DE"):
            before = len(posts)
            at2.sidebar.text_input[0].set_value(sym_).run()
            check(at2, f"2. Companie {sym_} cu LLM, înainte de generare")
            assert len(posts) == before, "modelul nu se cheamă fără buton"
            assert next(b.label for b in at2.button if b.key == "llm_company_btn") == "Analizează", sym_
            at2.button(key="llm_company_btn").click().run()
            check(at2, f"2. Companie {sym_} cu LLM, generarea")
            warn_ = [str(w.value) for w in at2.warning if "LLM" in str(w.value) or "Analiza nu se poate" in str(w.value)]
            assert len(posts) == before + 2 and not warn_, (sym_, len(posts) - before, warn_)
            html_ = "".join(str(e.value) for e in at2.markdown if 'class="llm-answer"' in str(e.value))
            assert "<mark>987,65</mark>" in html_ and "Verdictul pe reguli" in html_, sym_
            file_ = [f for f in os.listdir(snap_dir) if f.startswith(f"analiza_companie_{sym_}_")]
            assert len(file_) == 1, (sym_, os.listdir(snap_dir))
            rec = _json.load(open(os.path.join(snap_dir, file_[0]), encoding="utf-8"))
            secs = rec["instantaneu"]["sectiuni"]
            if sym_ == "AAPL":
                assert "AAPL" in at2.session_state["ins_loaded"] and "AAPL" in at2.session_state["own_loaded"], "cardurile SEC necerute"
            need = {"companie", "indicatori", "moment", "dcf", "criterii", RULES_ID, SIGNALS_ID, MARKS_ID, POSITION_ID}
            assert need <= set(secs), f"{sym_}: lipsesc {need - set(secs)}"
            print(f"  {sym_}: {len(secs)} secțiuni {sorted(secs)}, {sum(len(x['valori']) for x in secs.values())} fapte, "
                  f"{sum(len(m['content']) for m in posts[before]['messages'])} caractere, {rec['verdict']['eticheta']}; {rec['insigna']}")
            for s_ in ("companie", "scor", "moment", "aritmetica", SIGNALS_ID, POSITION_ID, RULES_ID, "dcf", "sanatate", "crestere_sursa"):
                print(f"    {s_}: {secs.get(s_, {}).get('valori')}")
        n_ = len(posts)
        at2.sidebar.text_input[0].set_value("AAPL").run()
        assert len(posts) == n_ and any("llm-answer" in str(e.value) for e in at2.markdown), "analiza AAPL nu se reia"
        at2.sidebar.text_input[0].set_value("FONDETF").run()
        check(at2, "2. ETF cu LLM")
        assert not [b for b in at2.button if b.key == "llm_company_btn"], "ETF-ul nu trebuie să aibă analiza companiei"
    requests.get, requests.post = _get_prev, _post_prev

    # 24.12.2026: Yahoo fără ultimele ședințe la seriile SUA (cazul din 23.12) → avertisment; date la zi → niciunul
    import streamlit as _st
    import yfinance as yf
    lag_text = lambda t: [str(w.value) for w in t.warning if "Date SUA întârziate" in str(w.value)]
    radio().set_value("4. Piață Globală").run()
    assert not lag_text(at), f"avertisment fals de date întârziate: {lag_text(at)}"
    late = {"^GSPC", "^IXIC", "RSP", "XLK", "HYG"}

    def _late_download(tickers, *a, **k):
        out = fake_download(tickers, *a, **k)
        level = 0 if k.get("group_by") == "ticker" else 1
        if len(out) > 20:
            out.iloc[-6:, out.columns.get_level_values(level).isin(late)] = np.nan
        return out
    yf.download = _late_download
    _st.cache_data.clear()
    at.run()
    check(at, "4. Piață Globală cu date SUA întârziate")
    got = lag_text(at)
    assert len(got) == 1 and all(x in got[0] for x in ("indici (^GSPC, ^IXIC)", "lățimea pieței (RSP)", "sectoare (XLK)",
                                                       "credit HYG/IEF: ")), got
    assert "SPY" not in got[0], got
    print("Date SUA întârziate:", got[0])
    yf.download = fake_download
    _st.cache_data.clear()

    # P1, 27.12.2026: Yahoo picat (tabel gol, fără excepție) → N/A; după revenire, FĂRĂ golirea cache-ului, pilonii revin
    no_data = lambda t: [str(m.value) for m in t.markdown if "Fără date" in str(m.value)]
    yf.download = lambda tickers, *a, **k: fake_download(tickers, *a, **k).iloc[:0]
    at.run()
    check(at, "4. Piață Globală cu Yahoo picat",
          expected=("Date indisponibile sau eroare conexiune Yahoo", "Fără date acum: Yahoo"))
    down = " ".join(no_data(at))
    assert all(x in down for x in ("Credit", "Dolar", "Sectoare")), f"Yahoo picat, dar pilonii au date: {down!r}"
    yf.download = fake_download
    at.run()
    check(at, "4. Piață Globală după revenirea Yahoo")
    back = " ".join(no_data(at))
    assert not any(x in back for x in ("Credit", "Dolar", "Sectoare")), f"eșecul Yahoo a rămas în cache: {back!r}"
    print("Yahoo picat → N/A la Credit, Dolar, Sectoare; după revenire, pilonii au date fără golirea cache-ului")

    # P2, 27.12.2026: butonul cere din nou datele scorului (nu doar indicii și graficele macro)
    asked = []

    def _spy_download(tickers, *a, **k):
        asked.extend([tickers] if isinstance(tickers, str) else tickers)
        return fake_download(tickers, *a, **k)
    _hist = FakeTicker.history

    def _spy_history(self, *a, **k):
        asked.append(self.ticker)
        return _hist(self, *a, **k)
    yf.download, FakeTicker.history = _spy_download, _spy_history
    at.run()
    score_syms = {"HYG", "IEF", "UUP", "XLK", "XLP", "^VIX", "^TNX", "^IRX", "RSP", "^VIX3M"}
    assert not score_syms & set(asked), f"cereri Yahoo la o simplă rerulare: {score_syms & set(asked)}"
    next(b for b in at.button if "Reîmprospătează Piața" in b.label).click().run()
    check(at, "4. Piață Globală după „Reîmprospătează Piața”")
    assert score_syms <= set(asked), f"butonul nu a cerut din nou: {score_syms - set(asked)}"
    yf.download, FakeTicker.history = fake_download, _hist
    print("„Reîmprospătează Piața”: toate datele scorului cerute din nou")
    _st.cache_data.clear()

    for w in sorted(set(app_warnings)):
        problems.append(f"[avertisment în codul aplicației] {w}")
    print(f"Director testat: {APP_DIR}")
    print(f"Mesaje așteptate (informative): {len(notes)}")
    if problems:
        print(f"\nPROBLEME: {len(problems)}\n")
        for p in problems:
            print(p, "\n")
        sys.exit(1)
    print("OK: toate secțiunile au rulat fără excepții și fără erori neașteptate.")


if __name__ == "__main__":
    main()
