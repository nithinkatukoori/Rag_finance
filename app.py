import dateparser
import pandas as pd

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import re
import difflib
from dotenv import load_dotenv
import google.generativeai as genai

# ---------------------------
# ENV & GEMINI SETUP
# ---------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    # We won't stop the app—analytics works without Gemini.
    st.sidebar.warning("GEMINI_API_KEY not found in .env. NLP fallback will be disabled.")

# ---------------------------
# STREAMLIT PAGE
# ---------------------------
st.set_page_config(page_title="CSV RAG Analytics (Precise)", page_icon="📊", layout="wide")
st.title("📊 CSV RAG Analytics (Precise)")

# ---------------------------
# HELPERS
# ---------------------------
def filter_by_date(df, query, date_column="date"):
    """
    Filters the DataFrame based on a date phrase in the query.
    Requires that df[date_column] is in datetime format.
    """
    # Make sure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        df[date_column] = pd.to_datetime(df[date_column], errors='coerce')

    # Try parsing date phrases from query
    parsed_date = dateparser.parse(query, settings={"PREFER_DATES_FROM": "past"})
    if not parsed_date:
        return df  # No date found, return all data

    # Extract month/year
    month = parsed_date.month
    year = parsed_date.year

    # Filter matching month/year
    return df[(df[date_column].dt.month == month) & (df[date_column].dt.year == year)]

NUM_SYMS = r"[$€£₹, ]"

def clean_numeric_series(s: pd.Series) -> pd.Series:
    """Coerce strings like '₹1,23,456.00', '$1,234', '(123)', '45%' into floats."""
    if not pd.api.types.is_string_dtype(s) and not pd.api.types.is_object_dtype(s):
        # Already numeric
        return pd.to_numeric(s, errors="coerce")

    s2 = s.astype(str).str.strip()

    # Handle percentages (keep as numeric fraction of 100 only if column looks mostly %)
    pct_mask = s2.str.contains(r"%").fillna(False)
    s2_pct = s2.where(~pct_mask, s2.str.replace(r"%", "", regex=True))

    # Negative numbers in parentheses: (1234) -> -1234
    s2_pct = s2_pct.str.replace(r"^\((.*)\)$", r"-\1", regex=True)

    # Remove currency symbols, commas, spaces
    s2_pct = s2_pct.str.replace(NUM_SYMS, "", regex=True)

    # Coerce
    out = pd.to_numeric(s2_pct, errors="coerce")

    # If a lot of % detected, divide those rows by 100
    if pct_mask.sum() > 0 and pct_mask.mean() > 0.5:
        out = out.where(~pct_mask, out / 100.0)

    return out

def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        # try to coerce string/object columns that look numeric-ish
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            # Heuristic: if >25% of non-null cells look like numbers/currency/percent
            sample = df[c].dropna().astype(str).head(200)
            if len(sample) == 0:
                continue
            looks_num = sample.str.contains(rf"^\(?[{NUM_SYMS}]*\d", regex=True) | sample.str.contains(r"%")
            if looks_num.mean() > 0.25:
                df[c] = clean_numeric_series(df[c])
    return df

def add_parsed_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Try converting any date-like columns to datetime (without overwriting originals)."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            # Try parsing
            parsed = pd.to_datetime(df[c], errors="coerce", infer_datetime_format=True)
            # Accept if at least 30% parse
            if parsed.notna().mean() > 0.3:
                df[c + "__dt"] = parsed
    return df

OPS = {
    "sum": ["sum", "total", "add", "aggregate", "overall"],
    "mean": ["average", "mean", "avg"],
    "median": ["median"],
    "max": ["max", "maximum", "highest", "largest"],
    "min": ["min", "minimum", "lowest", "smallest"],
    "count": ["count", "rows", "entries", "how many"],
    "nunique": ["unique", "distinct", "cardinality"]
}

def detect_op(query: str) -> str | None:
    q = query.lower()
    for op, keys in OPS.items():
        for k in keys:
            if re.search(rf"\b{k}\b", q):
                return op
    # special: "total revenue" often implies sum
    if re.search(r"\btotal\b", q):
        return "sum"
    return None

def best_match_column(query: str, columns: list[str]) -> tuple[str | None, float]:
    """Return (column, confidence[0..1]) using fuzzy match against column names."""
    q = query.lower()
    scores = []
    for c in columns:
        cname = c.lower()
        # exact token presence gets a boost
        token_hit = 1.0 if re.search(rf"\b{re.escape(cname)}\b", q) else 0.0
        ratio = difflib.SequenceMatcher(None, cname, q).ratio()
        score = max(token_hit * 1.2, ratio)  # token > ratio
        scores.append((c, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return (scores[0] if scores else (None, 0.0))

def extract_years(query: str) -> list[int]:
    return [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", query)]

def filter_by_values(df: pd.DataFrame, query: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Tries simple filters:
    - Year filters if any __dt columns exist (e.g., 'in 2023', 'between 2021 and 2023').
    - Category equality like 'for East' or 'region east' by exact string match in a single column.
    """
    df2 = df.copy()
    notes = []

    # Year filters
    years = extract_years(query)
    dt_cols = [c for c in df2.columns if c.endswith("__dt")]
    if dt_cols and years:
        c = dt_cols[0]  # choose the first parsed date column
        if len(years) == 1:
            y = years[0]
            df2 = df2[df2[c].dt.year == y]
            notes.append(f"filtered year = {y} (column: {c.replace('__dt','')})")
        elif len(years) >= 2:
            y1, y2 = min(years[:2]), max(years[:2])
            df2 = df2[(df2[c].dt.year >= y1) & (df2[c].dt.year <= y2)]
            notes.append(f"filtered {y1}–{y2} (column: {c.replace('__dt','')})")

    # Simple category filter: look for a single quoted token or a word after 'for'/'in'
    m_quoted = re.findall(r"'([^']+)'|\"([^\"]+)\"", query)
    candidates = [x[0] or x[1] for x in m_quoted] if m_quoted else []
    if not candidates:
        m_for = re.search(r"\b(?:for|in|where)\s+([A-Za-z0-9_\- ]{2,})\b", query.lower())
        if m_for:
            candidates = [m_for.group(1).strip()]

    applied = False
    for cand in candidates:
        cand_l = str(cand).strip().lower()
        # Try match against string-like columns
        str_cols = [c for c in df2.columns if df2[c].dtype == object]
        hit_cols = [c for c in str_cols if df2[c].astype(str).str.lower().eq(cand_l).any()]
        if len(hit_cols) == 1:
            c = hit_cols[0]
            df2 = df2[df2[c].astype(str).str.lower() == cand_l]
            notes.append(f"filtered {c} = '{cand}'")
            applied = True
            break
    return df2, notes

def compute_stat(df: pd.DataFrame, op: str, target_col: str | None) -> tuple[float | int, str]:
    if op == "count":
        val = int(len(df))
        return val, "row count"
    if target_col is None:
        raise ValueError("No target column identified for the requested operation.")
    series = df[target_col]
    if op == "sum":
        return float(series.sum()), f"sum({target_col})"
    if op == "mean":
        return float(series.mean()), f"mean({target_col})"
    if op == "median":
        return float(series.median()), f"median({target_col})"
    if op == "max":
        return float(series.max()), f"max({target_col})"
    if op == "min":
        return float(series.min()), f"min({target_col})"
    if op == "nunique":
        return int(series.nunique(dropna=True)), f"nunique({target_col})"
    raise ValueError("Unsupported operation.")

def format_number(x, decimals: int):
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, (float, np.floating)):
        fmt = f"{{:,.{decimals}f}}"
        return fmt.format(float(x))
    return str(x)

def query_gemini_fallback(user_query: str, json_data: list[dict]) -> str:
    if not GEMINI_API_KEY:
        return "NLP fallback disabled (no GEMINI_API_KEY)."
    prompt = f"""
You are a helpful assistant. Use ONLY the JSON data below for context.

DATA (JSON):
{json.dumps(json_data, indent=2)[:100000]}

Question: {user_query}

Answer briefly and to the point.
"""
    model = genai.GenerativeModel("gemini-1.5-flash")
    try:
        resp = model.generate_content(prompt)
        return resp.text
    except Exception as e:
        return f"(Gemini fallback error: {e})"

# ---------------------------
# UI: FILE UPLOAD
# ---------------------------
df = pd.read_csv("sheet.csv")
csv_path = "sheet.csv"  # file should be in same folder as app.py
if not os.path.exists(csv_path):
    st.error(f"CSV file '{csv_path}' not found in app folder.")
    st.stop()

decimals = st.sidebar.number_input("Decimal places", min_value=0, max_value=10, value=2, help="Formatting only; does not affect calculations.")
use_nlp_fallback = st.sidebar.checkbox("Enable Gemini fallback for non-analytic questions", value=True)
x=0
if x==0:
    raw_df = pd.read_csv(csv_path)
    df = add_parsed_dates(coerce_numeric_columns(raw_df))

    # JSON export (records)
    json_records = raw_df.to_dict(orient="records")
    st.download_button("⬇️ Download JSON (records)", data=json.dumps(json_records, indent=2), file_name="data.json", mime="application/json")

    st.subheader("Preview")
    st.dataframe(raw_df, use_container_width=True)

    user_q = st.text_input("Ask a question (e.g., 'total revenue', 'average price in 2023', 'max sales for \"East\"')")

    if st.button("Get Answer"):
        with st.spinner("Computing..."):
            q = user_q.strip()
            op = detect_op(q)

            # Choose target column (for ops that need it)
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            target_col = None
            conf = 0.0

            if op not in (None, "count",):  # count doesn't need a numeric column
                # try to pick best numeric column that matches the query
                if numeric_cols:
                    target_col, conf = best_match_column(q, numeric_cols)
                if not target_col:
                    st.error("Couldn't determine which numeric column to use. Please include the column name in your question.")
                    st.stop()
                # If confidence is low, avoid guessing to preserve accuracy.
                if conf < 0.55 and not re.search(rf"\b{re.escape(target_col.lower())}\b", q.lower()):
                    st.error(f"Low confidence mapping to column '{target_col}'. Please mention the exact column name in your question.")
                    st.stop()

            # Apply simple filters from query
            df_filtered, filter_notes = filter_by_values(df, q)

            # Safety: ensure the target column exists in filtered df
            if target_col and target_col not in df_filtered.columns:
                st.error(f"Column '{target_col}' not found after filtering.")
                st.stop()

            # If the op is unknown but question looks analytical, hint user.
            if op is None:
                # If question contains any numeric col name, tell user to specify op, else fallback
                nc, nconf = best_match_column(q, numeric_cols)
                if nconf >= 0.6:
                    st.warning("Please specify the operation (e.g., sum/total, average/mean, max, min, count).")
                    st.stop()
                # Non-analytic → try Gemini fallback
                if use_nlp_fallback:
                    answer = query_gemini_fallback(q, json_records)
                    st.subheader("Answer")
                    st.write(answer)
                else:
                    st.info("Question not recognized as an analytical calculation and NLP fallback is disabled.")
                st.stop()

            # Compute
            try:
                value, expr = compute_stat(df_filtered, op, target_col)
            except Exception as e:
                st.error(f"Computation error: {e}")
                st.stop()

            # Prepare outputs
            formatted = format_number(value, decimals)
            subset_rows = len(df_filtered)
            total_rows = len(df)
            op_nice = {
                "sum": "Total",
                "mean": "Average",
                "median": "Median",
                "max": "Maximum",
                "min": "Minimum",
                "count": "Count",
                "nunique": "Unique count",
            }.get(op, op)

            # --- Required two-part answer ---
            st.subheader("✅ Accurate answer")
            if op == "count":
                st.success(f"{op_nice}: {formatted}")
            else:
                st.success(f"{op_nice} of {target_col}: {formatted}")

            # 1–2 line explanation
            st.subheader("🧾 Explanation (brief)")
            expl_bits = []
            if filter_notes:
                expl_bits.append("; ".join(filter_notes))
            scope_txt = f"computed over {subset_rows:,} row(s)"
            if subset_rows != total_rows:
                scope_txt += f" (from {total_rows:,} total)"
            st.info(
                f"Performed {expr} with cleaned numeric parsing; {scope_txt}. "
                + (f"Confidence column match='{target_col}' ({conf:.2f})." if target_col else "")
            )

else:
    st.info("Upload a CSV to begin.")
