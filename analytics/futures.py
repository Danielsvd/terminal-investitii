"""Variația zilei la mărfuri (futures), pe același contract. Pur (fără `st.*`, fără rețea).

De ce: simbolul continuu Yahoo („BZ=F”) amestecă scadențele. Prețul curent vine din contractul activ, iar închiderea
de ieri poate veni din cel dinainte. Pe 24.12.2026: Brent −3,11% afișat față de −0,70% real, gaz −13,60% față de −3,77%.
Yahoo spune contractul în `info["underlyingSymbol"]` („BZH27.NYM”), iar contractul are istoricul lui.

Doar pentru variația zilei. Seriile lungi rămân pe simbolul continuu: un singur contract nu are istoric de ani.
"""
import re

import pandas as pd

_CONTRACT = re.compile(r"([A-Z0-9]{1,3})[FGHJKMNQUVXZ]\d{2}\.[A-Z]{3}")


def valid_contract(symbol, contract):
    """`contract` dacă arată ca un contract al simbolului continuu („BZ=F” → „BZH27.NYM”), altfel None."""
    m = _CONTRACT.fullmatch(str(contract or "").strip().upper())
    return m.group(0) if m and symbol.upper() == f"{m.group(1)}=F" else None


def _dates(series):
    idx = pd.DatetimeIndex(series.index)
    return (idx.tz_localize(None) if idx.tz is not None else idx).normalize()


def same_contract_closes(closes, contracts):
    """`closes` cu fiecare coloană de futures înlocuită de închiderile contractului ei; coloanele contractelor se scot.

    `contracts`: {simbol continuu: contract sau None}. Fără contract, fără istoricul lui sau cu istoricul rămas în urma
    simbolului continuu, din coloană rămâne doar ultima închidere: prețul se vede, variația devine N/A, nu un procent
    între două contracte."""
    out = closes.drop(columns=[c for c in contracts.values() if c and c in closes.columns])
    for sym, contract in contracts.items():
        if sym not in closes.columns:
            continue
        generic = closes[sym].dropna()
        own = closes[contract].dropna() if contract and contract in closes.columns else pd.Series(dtype="float64")
        if len(generic) and (not len(own) or _dates(own).max() < _dates(generic).max()):
            own = generic.iloc[-1:]
        out[sym] = own.reindex(closes.index)
    return out
