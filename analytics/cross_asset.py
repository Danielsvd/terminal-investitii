"""Mesajele de lângă „Matricea Cross-Asset” („4. Piață Globală”). Pur (fără `st.*`, fără rețea).

O corelație spune că două active se mișcă împreună sau invers, nu în ce direcție și nici de ce: pe date sintetice,
aurul −27% și dolarul −16% dau +0,63. De aceea mesajele arată și randamentul pe aceeași perioadă (P8, 27.12.2026).
Pragurile sunt orientative, netestate."""
import numpy as np
import pandas as pd

from data.helpers import ro

STOCKS, BONDS, GOLD, DOLLAR = "Acțiuni (SPY)", "Bonduri (TLT)", "Aur (GLD)", "Dolar (UUP)"
STOCK_BOND_BAND, STOCK_DOLLAR_LIMIT, GOLD_DOLLAR_LIMIT = 0.4, -0.5, 0.3


def period_returns(closes):
    """{coloană: randament (fracție)} între prima și ultima zi în care toate activele au preț; {} sub două zile."""
    both = pd.DataFrame(closes).dropna(how="any")
    if len(both) < 2:
        return {}
    return {str(c): float(v) for c, v in (both.iloc[-1] / both.iloc[0] - 1.0).items() if np.isfinite(v)}


def _corr(matrix, a, b):
    try:
        v = float(matrix.loc[a, b])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return v if np.isfinite(v) else None


def _direction(returns, *items):
    """„ Pe 3 luni: aur −27,0%, dolar −16,0%.”; gol dacă lipsește vreun randament."""
    values = [(name, (returns or {}).get(key)) for name, key in items]
    if any(v is None for _, v in values):
        return ""
    return " Pe 3 luni: " + ", ".join(f"{name} {ro(v * 100):+.1f}%" for name, v in values) + "."


def messages(matrix, returns):
    """[(tipul casetei Streamlit, text)] din corelațiile pe 3 luni și randamentele pe aceeași perioadă."""
    out = []
    v = _corr(matrix, STOCKS, BONDS)
    if v is not None:
        head = "**Acțiuni și obligațiuni:**"
        if v > STOCK_BOND_BAND:
            out.append(("error", f"🔗 {head} se mișcă împreună ({ro(v):+.2f}): obligațiunile au compensat puțin scăderile acțiunilor."))
        elif v < -STOCK_BOND_BAND:
            out.append(("success", f"✅ {head} se mișcă invers ({ro(v):+.2f}): obligațiunile au atenuat mișcările acțiunilor."))
        else:
            out.append(("warning", f"⚖️ {head} fără legătură clară ({ro(v):+.2f})."))
    v = _corr(matrix, STOCKS, DOLLAR)
    if v is not None and v < STOCK_DOLLAR_LIMIT:
        out.append(("info", f"💵 **Dolar și acțiuni:** se mișcă invers ({ro(v):+.2f})."
                            + _direction(returns, ("dolar", DOLLAR), ("S&P 500", STOCKS))))
    v = _corr(matrix, GOLD, DOLLAR)
    if v is not None and v > GOLD_DOLLAR_LIMIT:
        out.append(("warning", f"🥇 **Aur și dolar:** se mișcă împreună ({ro(v):+.2f})."
                               + _direction(returns, ("aur", GOLD), ("dolar", DOLLAR))))
    return out
