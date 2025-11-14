#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sqlite3
import re
from typing import List, Set, Tuple

DB_PATH = "data/flight_database.db"  # <- set your path

# ---------- catalog helpers ----------

def list_tables(c) -> List[str]:
    q = "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%';"
    return [r[0] for r in c.execute(q).fetchall()]

def table_columns(c, table: str) -> List[Tuple[int, str, str, int, str, int]]:
    # returns: cid, name, type, notnull, dflt_value, pk
    return c.execute(f"PRAGMA table_info('{table}')").fetchall()

# ---------- regex matchers for flexible schemas ----------

CITY_CODE_RE     = re.compile(r"^city.*code$", re.I)
CITY_NAME_RE     = re.compile(r"^city.*name$", re.I)
AIRLINE_CODE_RE  = re.compile(r"^airline.*code$", re.I)
AIRLINE_NAME_RE  = re.compile(r"^airline.*name$", re.I)

# ---------- quoting helpers ----------

def sql_single_quote(s: str) -> str:
    """Return s wrapped in single quotes for SQL, escaping internal single quotes."""
    return "'" + s.replace("'", "''") + "'"

def quote_values(values: List[str]) -> List[str]:
    """Quote each non-empty string value for SQL tokens."""
    out = []
    for v in values:
        v = (v or "").strip()
        if not v:
            continue
        out.append(sql_single_quote(v))
    return out

# ---------- city code/name extraction ----------

def _find_table_with_cols(c, want_code_re, want_name_re):
    for t in list_tables(c):
        cols = [colname for _, colname, *_ in table_columns(c, t)]
        code_col = next((cn for cn in cols if want_code_re.match(cn)), None)
        name_col = next((cn for cn in cols if want_name_re.match(cn)), None)
        if code_col and name_col:
            return t, code_col, name_col
    return None, None, None

def get_city_strings(c) -> List[str]:
    out: Set[str] = set()

    # 1) table containing both city_code-like and city_name-like columns
    t, code_col, name_col = _find_table_with_cols(c, CITY_CODE_RE, CITY_NAME_RE)
    if t:
        q = f"""
            SELECT DISTINCT {code_col}, {name_col}
            FROM '{t}'
            WHERE {code_col} IS NOT NULL OR {name_col} IS NOT NULL
        """
        for code, name in c.execute(q).fetchall():
            if code is not None:
                s = str(code).strip()
                if s: out.add(s)
            if name is not None:
                s = str(name).strip()
                if s: out.add(s)
        return sorted(out)

    # 2) airport_service(city_code) JOIN a city-like table
    city_table, city_code_col, city_name_col = _find_table_with_cols(c, CITY_CODE_RE, CITY_NAME_RE)
    airport_service_table, airport_city_code_col = None, None
    for t in list_tables(c):
        cols = [colname for _, colname, *_ in table_columns(c, t)]
        if t.lower() == "airport_service" and any(CITY_CODE_RE.match(cn) for cn in cols):
            airport_service_table = t
            airport_city_code_col = next(cn for cn in cols if CITY_CODE_RE.match(cn))
            break
    if city_table and airport_service_table:
        q = f"""
            SELECT DISTINCT s.{airport_city_code_col}, c.{city_name_col}
            FROM '{airport_service_table}' AS s
            JOIN '{city_table}' AS c
              ON c.{city_code_col} = s.{airport_city_code_col}
            WHERE s.{airport_city_code_col} IS NOT NULL
        """
        try:
            for code, name in c.execute(q).fetchall():
                if code is not None:
                    s = str(code).strip()
                    if s: out.add(s)
                if name is not None:
                    s = str(name).strip()
                    if s: out.add(s)
            return sorted(out)
        except Exception:
            pass

    return sorted(out)

# ---------- airline code/name extraction ----------

def get_airline_strings(c) -> List[str]:
    out: Set[str] = set()

    # 1) table containing both airline_code-like and airline_name-like columns
    t, code_col, name_col = _find_table_with_cols(c, AIRLINE_CODE_RE, AIRLINE_NAME_RE)
    if t:
        q = f"""
            SELECT DISTINCT {code_col}, {name_col}
            FROM '{t}'
            WHERE {code_col} IS NOT NULL OR {name_col} IS NOT NULL
        """
        for code, name in c.execute(q).fetchall():
            if code is not None:
                s = str(code).strip()
                if s: out.add(s)
            if name is not None:
                s = str(name).strip()
                if s: out.add(s)
        return sorted(out)

    # 2) fallback: distinct airline_code-like values from any table (e.g., flight.airline_code)
    for t in list_tables(c):
        cols = [colname for _, colname, *_ in table_columns(c, t)]
        acols = [cn for cn in cols if AIRLINE_CODE_RE.match(cn)]
        for ac in acols:
            q = f"SELECT DISTINCT {ac} FROM '{t}' WHERE {ac} IS NOT NULL"
            for (code,) in c.execute(q).fetchall():
                s = str(code).strip()
                if s: out.add(s)

    return sorted(out)

# ---------- identifier names (tables + columns) ----------

def get_identifier_names(c) -> List[str]:
    names: Set[str] = set()
    id_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for t in list_tables(c):
        if id_re.match(t):
            names.add(t)
        for _, colname, *_ in table_columns(c, t):
            if id_re.match(colname):
                names.add(colname)
    return sorted(names)

# ---------- pretty printer ----------

def print_list(varname: str, items: List[str]):
    print(f"{varname} = [")
    for i, x in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        print(f'    "{x}"{comma}')
    print("]")

# ---------- run as script ----------

def extract_airport_tokens():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # raw strings from DB
    city_values_raw    = get_city_strings(c)
    airline_values_raw = get_airline_strings(c)
    identifiers        = get_identifier_names(c)

    conn.close()

    # wrap string values in single quotes for SQL-token use
    CITY_STRING_TOKENS    = quote_values(city_values_raw)
    AIRLINE_STRING_TOKENS = quote_values(airline_values_raw)
    IDENTIFIER_TOKENS     = identifiers  # identifiers stay unquoted

    return CITY_STRING_TOKENS, AIRLINE_STRING_TOKENS, IDENTIFIER_TOKENS

if __name__ == "__main__":
    extract_airport_tokens()
    CITY_STRING_TOKENS, AIRLINE_STRING_TOKENS, IDENTIFIER_TOKENS = extract_airport_tokens()
    print_list("CITY_STRING_TOKENS", CITY_STRING_TOKENS)
    print()
    print_list("AIRLINE_STRING_TOKENS", AIRLINE_STRING_TOKENS)
    print()
    print_list("IDENTIFIER_TOKENS", IDENTIFIER_TOKENS)

