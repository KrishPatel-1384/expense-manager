import calendar
import datetime as dt
import hashlib
import hmac
import os
import secrets
import time
from typing import Literal

import pandas as pd
import plotly.express as px
import psycopg2
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Page Config & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SpendLens AI — Expense Manager",
    layout="wide",
    initial_sidebar_state="expanded",
)

FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Transport & Fuel",
    "Utilities & Bills",
    "Rent & Housing",
    "Shopping",
    "Entertainment",
    "Health & Fitness",
    "Subscriptions",
    "Travel",
    "Other",
]
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash", "Net Banking", "Wallet", "Other"]
FREQUENCIES = ["Weekly", "Monthly", "Quarterly", "Yearly"]


# ---------------------------------------------------------------------------
# Pydantic Schemas for Gemini Structured Output
# ---------------------------------------------------------------------------
CategoryType = Literal[
    "Food & Dining",
    "Groceries",
    "Transport & Fuel",
    "Utilities & Bills",
    "Rent & Housing",
    "Shopping",
    "Entertainment",
    "Health & Fitness",
    "Subscriptions",
    "Travel",
    "Other",
]

PaymentType = Literal[
    "UPI", "Credit Card", "Debit Card", "Cash", "Net Banking", "Wallet", "Other"
]


class ExtractedExpense(BaseModel):
    merchant: str = Field(description="Merchant, vendor, or payee name.")
    amount: float = Field(description="Total amount paid as a positive number.")
    currency: str = Field(default="INR", description="3-letter currency code, e.g. INR, USD.")
    date: str = Field(description="Transaction date in YYYY-MM-DD format. Use today if missing.")
    category: CategoryType = Field(description="Best matching expense category.")
    payment_method: PaymentType = Field(description="Payment method used.")
    notes: str = Field(description="Brief 1-line summary of items or transaction reference.")


class BulkStatementResult(BaseModel):
    transactions: list[ExtractedExpense] = Field(
        description="List of all debit/expense transactions extracted from the document. Exclude credits, refunds, and balance lines."
    )


class CategoryAssignment(BaseModel):
    row_index: int
    merchant: str
    category: CategoryType
    payment_method: PaymentType


class BatchCategoryResult(BaseModel):
    assignments: list[CategoryAssignment]


# ---------------------------------------------------------------------------
# Utility & Auth Helpers
# ---------------------------------------------------------------------------
def parse_iso_date(date_str: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(date_str).strip()[:10])
    except Exception:
        parsed = pd.to_datetime(date_str, errors="coerce", dayfirst=True)
        return parsed.date() if pd.notna(parsed) else dt.date.today()


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 100_000)
    return dk.hex(), salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    computed_hash, _ = hash_password(password, salt)
    return hmac.compare_digest(computed_hash, stored_hash)


def get_secret(key: str) -> str:
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, "")


# ---------------------------------------------------------------------------
# Supabase PostgreSQL Persistence Layer
# ---------------------------------------------------------------------------
def get_conn():
    db_url = get_secret("DATABASE_URL")
    if not db_url:
        st.error("Service configuration error: missing DATABASE_URL in secrets.")
        st.stop()
    return psycopg2.connect(db_url, sslmode="require")


@st.cache_resource
def init_db():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS expenses (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    date TEXT NOT NULL,
                    merchant TEXT NOT NULL,
                    category TEXT NOT NULL,
                    amount DOUBLE PRECISION NOT NULL,
                    payment_method TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    source TEXT DEFAULT 'Manual'
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS budgets (
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    category TEXT NOT NULL,
                    monthly_limit DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY (user_id, category)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS recurring (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    merchant TEXT NOT NULL,
                    category TEXT NOT NULL,
                    amount DOUBLE PRECISION NOT NULL,
                    payment_method TEXT NOT NULL,
                    frequency TEXT NOT NULL,
                    next_due_date TEXT NOT NULL,
                    active INTEGER DEFAULT 1
                )
                """
            )
        conn.commit()
    finally:
        conn.close()


def create_user(username: str, password: str) -> tuple[bool, str, dict | None]:
    clean_user = username.strip().lower()
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters.", None

    pw_hash, salt = hash_password(password)
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, password_hash, salt, created_at) VALUES (%s, %s, %s, %s) RETURNING id",
                (clean_user, pw_hash, salt, dt.datetime.now().isoformat()),
            )
            new_id = cur.fetchone()[0]
        conn.commit()
        return True, "Account created.", {"id": new_id, "username": clean_user}
    except psycopg2.IntegrityError:
        conn.rollback()
        return False, "Username already exists. Please log in or choose another.", None
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> tuple[bool, str, dict | None]:
    clean_user = username.strip().lower()
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, username, password_hash, salt FROM users WHERE username=%s",
                (clean_user,),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return False, "Invalid username or password.", None
    uid, uname, pw_hash, salt = row
    if not verify_password(password, pw_hash, salt):
        return False, "Invalid username or password.", None
    return True, "Logged in.", {"id": uid, "username": uname}


def load_expenses(user_id: int) -> pd.DataFrame:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, date, merchant, category, amount, payment_method, notes, source "
                "FROM expenses WHERE user_id=%s ORDER BY date DESC, id DESC",
                (int(user_id),),
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
    finally:
        conn.close()

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def add_expense(user_id: int, date_str, merchant, category, amount, payment_method, notes="", source="Manual"):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO expenses (user_id, date, merchant, category, amount, payment_method, notes, source)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (int(user_id), str(date_str), merchant, category, float(amount), payment_method, notes, source),
            )
        conn.commit()
    finally:
        conn.close()


def update_expense(user_id: int, row_id, date_str, merchant, category, amount, payment_method, notes):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE expenses
                SET date=%s, merchant=%s, category=%s, amount=%s, payment_method=%s, notes=%s
                WHERE id=%s AND user_id=%s
                """,
                (str(date_str), merchant, category, float(amount), payment_method, notes, int(row_id), int(user_id)),
            )
        conn.commit()
    finally:
        conn.close()


def delete_expenses(user_id: int, ids):
    if not ids:
        return
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.executemany(
                "DELETE FROM expenses WHERE id=%s AND user_id=%s",
                [(int(i), int(user_id)) for i in ids],
            )
        conn.commit()
    finally:
        conn.close()


def load_budgets(user_id: int) -> dict:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT category, monthly_limit FROM budgets WHERE user_id=%s",
                (int(user_id),),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    return {cat: float(lim) for cat, lim in rows}


def save_budget(user_id: int, category: str, limit: float):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if limit <= 0:
                cur.execute(
                    "DELETE FROM budgets WHERE user_id=%s AND category=%s",
                    (int(user_id), category),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO budgets (user_id, category, monthly_limit)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id, category)
                    DO UPDATE SET monthly_limit = EXCLUDED.monthly_limit
                    """,
                    (int(user_id), category, float(limit)),
                )
        conn.commit()
    finally:
        conn.close()


def load_recurring(user_id: int) -> pd.DataFrame:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, merchant, category, amount, payment_method, frequency, next_due_date, active "
                "FROM recurring WHERE user_id=%s ORDER BY next_due_date ASC",
                (int(user_id),),
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
    finally:
        conn.close()

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["next_due_date"] = pd.to_datetime(df["next_due_date"]).dt.date
    return df


def add_recurring(user_id: int, merchant, category, amount, payment_method, frequency, next_due_date):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO recurring (user_id, merchant, category, amount, payment_method, frequency, next_due_date, active)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 1)
                """,
                (int(user_id), merchant, category, float(amount), payment_method, frequency, str(next_due_date)),
            )
        conn.commit()
    finally:
        conn.close()


def advance_date(d: dt.date, frequency: str) -> dt.date:
    if frequency == "Weekly":
        return d + dt.timedelta(days=7)
    months = {"Monthly": 1, "Quarterly": 3, "Yearly": 12}.get(frequency, 1)
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return dt.date(y, m, day)


def log_recurring_item(user_id: int, rec_row):
    add_expense(
        user_id=user_id,
        date_str=dt.date.today().isoformat(),
        merchant=rec_row["merchant"],
        category=rec_row["category"],
        amount=rec_row["amount"],
        payment_method=rec_row["payment_method"],
        notes=f"Recurring ({rec_row['frequency']})",
        source="Recurring",
    )
    next_dt = advance_date(rec_row["next_due_date"], rec_row["frequency"])
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE recurring SET next_due_date=%s WHERE id=%s AND user_id=%s",
                (next_dt.isoformat(), int(rec_row["id"]), int(user_id)),
            )
        conn.commit()
    finally:
        conn.close()


def toggle_recurring_active(user_id: int, rec_id: int, current_active: int):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE recurring SET active=%s WHERE id=%s AND user_id=%s",
                (0 if current_active else 1, int(rec_id), int(user_id)),
            )
        conn.commit()
    finally:
        conn.close()


def delete_recurring(user_id: int, rec_id: int):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM recurring WHERE id=%s AND user_id=%s",
                (int(rec_id), int(user_id)),
            )
        conn.commit()
    finally:
        conn.close()


def seed_demo_data(user_id: int):
    today = dt.date.today()
    demo_expenses = [
        (today - dt.timedelta(days=1), "Swiggy", "Food & Dining", 485.0, "UPI", "Dinner order", "AI Scan"),
        (today - dt.timedelta(days=2), "Blinkit", "Groceries", 1320.0, "UPI", "Milk, veggies, snacks", "AI Scan"),
        (today - dt.timedelta(days=3), "IndianOil Petrol", "Transport & Fuel", 1500.0, "Credit Card", "Fuel refill", "Manual"),
        (today - dt.timedelta(days=4), "Torrent Power", "Utilities & Bills", 2450.0, "Net Banking", "Electricity bill", "AI Scan"),
        (today - dt.timedelta(days=5), "Amazon India", "Shopping", 3299.0, "Credit Card", "USB-C hub & cables", "AI Scan"),
        (today - dt.timedelta(days=7), "Zomato", "Food & Dining", 760.0, "UPI", "Weekend lunch", "AI Scan"),
        (today - dt.timedelta(days=9), "BookMyShow", "Entertainment", 680.0, "UPI", "Movie tickets", "Manual"),
        (today - dt.timedelta(days=12), "DMart", "Groceries", 2890.0, "Debit Card", "Monthly groceries", "AI Scan"),
        (today - dt.timedelta(days=15), "PG / Hostel Rent", "Rent & Housing", 9500.0, "UPI", "Monthly rent", "Recurring"),
    ]
    for row in demo_expenses:
        add_expense(user_id, *row)

    demo_budgets = {
        "__OVERALL__": 25000.0,
        "Food & Dining": 3000.0,
        "Groceries": 4000.0,
        "Shopping": 3000.0,
        "Utilities & Bills": 3000.0,
        "Transport & Fuel": 2500.0,
    }
    for cat, lim in demo_budgets.items():
        save_budget(user_id, cat, lim)

    demo_recurring = [
        ("PG / Hostel Rent", "Rent & Housing", 9500.0, "UPI", "Monthly", today + dt.timedelta(days=5)),
        ("JioFiber Broadband", "Utilities & Bills", 999.0, "UPI", "Monthly", today - dt.timedelta(days=1)),
        ("Spotify Premium", "Subscriptions", 119.0, "UPI", "Monthly", today + dt.timedelta(days=10)),
        ("Gym Membership", "Health & Fitness", 1200.0, "Debit Card", "Monthly", today + dt.timedelta(days=2)),
    ]
    for r in demo_recurring:
        add_recurring(user_id, *r)


def clear_all_data(user_id: int):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM expenses WHERE user_id=%s", (int(user_id),))
            cur.execute("DELETE FROM budgets WHERE user_id=%s", (int(user_id),))
            cur.execute("DELETE FROM recurring WHERE user_id=%s", (int(user_id),))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Gemini AI Functions (With Retry, Fallback & Multi-Entry Extraction)
# ---------------------------------------------------------------------------
def generate_with_retry(client, primary_model: str, contents, config, retries: int = 3):
    models_to_try = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    last_err = None

    for m in models_to_try:
        for attempt in range(retries):
            try:
                return client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    time.sleep(2 ** attempt)
                    continue
                raise
    raise last_err


def scan_receipt_with_gemini(api_key: str, model_id: str, file_bytes: bytes, mime_type: str) -> list[ExtractedExpense]:
    client = genai.Client(api_key=api_key)
    today_str = dt.date.today().isoformat()
    prompt = (
        f"Extract EVERY debit/expense transaction from this receipt, invoice, screenshot, or multi-page PDF statement. "
        f"If it is a single receipt or screenshot, return 1 item. If it is a statement with multiple rows, extract ALL debit rows across ALL pages without skipping any. "
        f"Ignore credits, deposits, salary, refunds, and running balance lines. "
        f"Today's date is {today_str}. Use {today_str} if a date is missing. Default currency to INR."
    )
    response = generate_with_retry(
        client,
        model_id,
        contents=[
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BulkStatementResult,
            temperature=0.1,
            max_output_tokens=65536,
        ),
    )
    return [t for t in response.parsed.transactions if t.amount > 0]


def extract_statement_pdf(api_key: str, model_id: str, file_bytes: bytes) -> list[ExtractedExpense]:
    client = genai.Client(api_key=api_key)
    today_str = dt.date.today().isoformat()
    prompt = (
        f"Extract ALL debit/expense transactions across ALL pages of this bank or credit card statement PDF. "
        f"Do not truncate or stop early. Ignore credits, deposits, salary, refunds, opening/closing balances, and headers. "
        f"Return amounts as positive numbers and dates in YYYY-MM-DD format (today is {today_str}). "
        f"Clean up UPI/NEFT/POS narration strings into readable merchant names."
    )
    response = generate_with_retry(
        client,
        model_id,
        contents=[
            types.Part.from_bytes(data=file_bytes, mime_type="application/pdf"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BulkStatementResult,
            temperature=0.1,
            max_output_tokens=65536,
        ),
    )
    return [t for t in response.parsed.transactions if t.amount > 0]


def categorize_csv_rows(api_key: str, model_id: str, rows_payload: list[dict]) -> dict[int, CategoryAssignment]:
    client = genai.Client(api_key=api_key)
    lines = "\n".join(
        f"{r['row_index']} | {r['description']} | ₹{r['amount']}" for r in rows_payload
    )
    prompt = (
        "Clean up each bank transaction description into a concise merchant name, "
        "assign the best expense category, and infer the payment method.\n\n"
        f"Rows (row_index | description | amount):\n{lines}"
    )
    response = generate_with_retry(
        client,
        model_id,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchCategoryResult,
            temperature=0.1,
        ),
    )
    return {a.row_index: a for a in response.parsed.assignments}


def answer_spending_question(
    api_key: str,
    model_id: str,
    question: str,
    expenses_df: pd.DataFrame,
    budgets: dict,
    recurring_df: pd.DataFrame,
    history: list[dict],
) -> str:
    client = genai.Client(api_key=api_key)
    today_str = dt.date.today().isoformat()

    ledger_csv = (
        expenses_df[["date", "merchant", "category", "amount", "payment_method", "notes"]]
        .head(400)
        .to_csv(index=False)
        if not expenses_df.empty
        else "No expenses recorded."
    )
    budgets_text = (
        "\n".join(f"- {k}: ₹{v:,.2f}" for k, v in budgets.items())
        if budgets
        else "No budgets configured."
    )
    rec_text = (
        recurring_df[["merchant", "category", "amount", "frequency", "next_due_date", "active"]].to_csv(index=False)
        if not recurring_df.empty
        else "No recurring expenses."
    )
    chat_context = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])

    system_prompt = (
        f"You are SpendLens AI, a sharp personal finance assistant. Today is {today_str}. "
        f"Answer the user's question accurately using ONLY the provided ledger, budgets, and recurring data. "
        f"Use ₹ (INR) formatting, show exact totals, and cite specific merchants/dates when helpful. "
        f"If the data doesn't contain enough info, say so clearly."
    )
    full_prompt = (
        f"### Expense Ledger (CSV)\n{ledger_csv}\n\n"
        f"### Monthly Budgets\n{budgets_text}\n\n"
        f"### Recurring Expenses\n{rec_text}\n\n"
        f"### Recent Conversation\n{chat_context}\n\n"
        f"### User Question\n{question}"
    )

    response = generate_with_retry(
        client,
        model_id,
        contents=full_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        ),
    )
    return response.text


def check_budget_alerts(user_id: int, category: str, month_str: str):
    df = load_expenses(user_id)
    budgets = load_budgets(user_id)
    if df.empty or not budgets:
        return
    df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
    mdf = df[df["month"] == month_str]

    if category in budgets:
        cat_spent = mdf[mdf["category"] == category]["amount"].sum()
        if cat_spent > budgets[category]:
            st.toast(
                f"Budget alert: {category} exceeded ₹{budgets[category]:,.0f} (spent ₹{cat_spent:,.0f})"
            )
    if "__OVERALL__" in budgets:
        total_spent = mdf["amount"].sum()
        if total_spent > budgets["__OVERALL__"]:
            st.toast(
                f"Overall monthly budget of ₹{budgets['__OVERALL__']:,.0f} exceeded!"
            )


# ---------------------------------------------------------------------------
# Initialize App State
# ---------------------------------------------------------------------------
init_db()
if "user" not in st.session_state:
    st.session_state.user = None
if "pending_scans" not in st.session_state:
    st.session_state.pending_scans = []
if "pending_statement_rows" not in st.session_state:
    st.session_state.pending_statement_rows = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ---------------------------------------------------------------------------
# Authentication Screen (Login for Returning Users / Sign Up for New Users)
# ---------------------------------------------------------------------------
def render_auth_page():
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        st.title("SpendLens AI")
        st.caption("Sign in to access your expenses, budgets, and AI receipt scanner.")

        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

        with tab_login:
            with st.form("login_form"):
                l_user = st.text_input("Username", placeholder="Enter your username")
                l_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                if st.form_submit_button("Login", type="primary", use_container_width=True):
                    ok, msg, user_obj = authenticate_user(l_user, l_pass)
                    if ok:
                        st.session_state.user = user_obj
                        st.session_state.pending_scans = []
                        st.session_state.pending_statement_rows = []
                        st.session_state.chat_history = []
                        st.rerun()
                    else:
                        st.error(msg)

        with tab_signup:
            with st.form("signup_form"):
                s_user = st.text_input("Choose a Username", placeholder="Minimum 3 characters")
                s_pass = st.text_input("Create Password", type="password", placeholder="Minimum 6 characters")
                s_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                if st.form_submit_button("Create Account", type="primary", use_container_width=True):
                    if s_pass != s_confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, user_obj = create_user(s_user, s_pass)
                        if ok:
                            st.session_state.user = user_obj
                            st.session_state.pending_scans = []
                            st.session_state.pending_statement_rows = []
                            st.session_state.chat_history = []
                            st.rerun()
                        else:
                            st.error(msg)


if st.session_state.user is None:
    render_auth_page()
    st.stop()

current_user = st.session_state.user
user_id = current_user["id"]

# ---------------------------------------------------------------------------
# Load API Key & Model Silently (Hidden from Users)
# ---------------------------------------------------------------------------
api_key = get_secret("GEMINI_API_KEY")
model_id = "gemini-3.8-flash"

# ---------------------------------------------------------------------------
# Sidebar — App Title, Account & Data Utilities
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("SpendLens AI")
    st.caption("Smart Receipt, Statement & Expense Tracker")
    st.markdown(f"Signed in as **{current_user['username']}**")
    if st.button("Logout", use_container_width=True):
        st.session_state.user = None
        st.session_state.pending_scans = []
        st.session_state.pending_statement_rows = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.subheader("Quick Actions")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Load Demo", use_container_width=True):
            seed_demo_data(user_id)
            st.toast("Demo data loaded!")
            st.rerun()
    with c2:
        if st.button("Clear All", use_container_width=True, type="secondary"):
            clear_all_data(user_id)
            st.session_state.pending_scans = []
            st.session_state.pending_statement_rows = []
            st.session_state.chat_history = []
            st.toast("All data cleared.")
            st.rerun()

# ---------------------------------------------------------------------------
# Global Due Recurring Alert Banner
# ---------------------------------------------------------------------------
rec_df = load_recurring(user_id)
if not rec_df.empty:
    due_df = rec_df[(rec_df["active"] == 1) & (rec_df["next_due_date"] <= dt.date.today())]
    if not due_df.empty:
        with st.container(border=True):
            col_msg, col_btn = st.columns([4, 1])
            col_msg.warning(
                f"**{len(due_df)} recurring expense(s) due** totaling **₹{due_df['amount'].sum():,.2f}**: "
                + ", ".join(due_df["merchant"].tolist())
            )
            if col_btn.button("Log All Due", type="primary", use_container_width=True):
                for _, r in due_df.iterrows():
                    log_recurring_item(user_id, r)
                st.toast(f"Logged {len(due_df)} recurring expense(s)!")
                st.rerun()

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_stmt, tab_dash, tab_budgets, tab_rec, tab_qa = st.tabs(
    [
        "AI Receipt Scanner",
        "Statement Import",
        "Dashboard & Ledger",
        "Monthly Budgets",
        "Recurring",
        "Ask AI",
    ]
)

# ========================== TAB 1: AI SCANNER ==============================
with tab_scan:
    st.subheader("Upload PDFs or Receipt Screenshots (Single or Batch)")
    col_u1, col_u2 = st.columns([3, 1])
    with col_u2:
        auto_add = st.toggle(
            "Auto-add immediately",
            value=False,
            help="ON: Saves extracted receipts directly. OFF: Lets you review and edit in a table first.",
        )

    uploaded_files = st.file_uploader(
        "Drop invoices, UPI screenshots, or bills here",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="receipt_uploader",
    )

    if uploaded_files:
        if st.button(f"Scan {len(uploaded_files)} File(s) with Gemini", type="primary"):
            if not api_key:
                st.error("Service configuration error: missing API key.")
            else:
                progress = st.progress(0, text="Starting AI scan...")
                added_count = 0
                extracted_count = 0
                for idx, uf in enumerate(uploaded_files):
                    progress.progress(
                        idx / len(uploaded_files),
                        text=f"Scanning {uf.name} ({idx + 1}/{len(uploaded_files)})...",
                    )
                    try:
                        mime = uf.type or (
                            "application/pdf" if uf.name.lower().endswith(".pdf") else "image/jpeg"
                        )
                        results = scan_receipt_with_gemini(api_key, model_id, uf.getvalue(), mime)
                        for result in results:
                            parsed_dt = parse_iso_date(result.date)
                            if auto_add:
                                add_expense(
                                    user_id=user_id,
                                    date_str=parsed_dt.isoformat(),
                                    merchant=result.merchant,
                                    category=result.category,
                                    amount=result.amount,
                                    payment_method=result.payment_method,
                                    notes=result.notes,
                                    source=f"AI ({uf.name})",
                                )
                                check_budget_alerts(user_id, result.category, parsed_dt.isoformat()[:7])
                                added_count += 1
                            else:
                                st.session_state.pending_scans.append(
                                    {
                                        "Save": True,
                                        "File": uf.name,
                                        "Date": parsed_dt,
                                        "Merchant": result.merchant,
                                        "Category": result.category,
                                        "Amount": float(result.amount),
                                        "Payment Method": result.payment_method,
                                        "Notes": result.notes,
                                    }
                                )
                                extracted_count += 1
                    except Exception as e:
                        st.error(f"Failed to scan **{uf.name}**: {e}")

                progress.progress(1.0, text="Scan complete!")
                if auto_add and added_count > 0:
                    st.success(f"Automatically logged {added_count} expense(s)!")
                    st.rerun()
                elif not auto_add and extracted_count > 0:
                    st.success(f"Extracted {extracted_count} expense(s) for review below.")

    if st.session_state.pending_scans:
        st.divider()
        st.markdown("#### Review Extracted Receipts")
        review_df = pd.DataFrame(st.session_state.pending_scans)
        edited_review = st.data_editor(
            review_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Save": st.column_config.CheckboxColumn("Save?", default=True),
                "Date": st.column_config.DateColumn("Date"),
                "Category": st.column_config.SelectboxColumn("Category", options=CATEGORIES),
                "Amount": st.column_config.NumberColumn("Amount (₹)", min_value=0.0, format="₹%.2f"),
                "Payment Method": st.column_config.SelectboxColumn("Payment", options=PAYMENT_METHODS),
            },
        )
        b1, b2 = st.columns([1, 4])
        if b1.button("Save Selected", type="primary", use_container_width=True):
            to_save = edited_review[edited_review["Save"] == True]
            for _, row in to_save.iterrows():
                d_str = str(row["Date"])
                add_expense(
                    user_id=user_id,
                    date_str=d_str,
                    merchant=row["Merchant"],
                    category=row["Category"],
                    amount=row["Amount"],
                    payment_method=row["Payment Method"],
                    notes=row["Notes"],
                    source=f"AI ({row['File']})",
                )
                check_budget_alerts(user_id, row["Category"], d_str[:7])
            st.session_state.pending_scans = []
            st.toast(f"Saved {len(to_save)} scanned expense(s)!")
            st.rerun()
        if b2.button("Discard Queue"):
            st.session_state.pending_scans = []
            st.rerun()

    st.divider()
    with st.expander("Add Expense Manually"):
        with st.form("manual_expense_form", clear_on_submit=True):
            mc1, mc2, mc3 = st.columns(3)
            m_merchant = mc1.text_input("Merchant / Payee", placeholder="e.g., Zomato, Uber")
            m_amount = mc2.number_input("Amount (₹)", min_value=0.0, step=10.0)
            m_date = mc3.date_input("Date", value=dt.date.today())

            mc4, mc5, mc6 = st.columns(3)
            m_cat = mc4.selectbox("Category", CATEGORIES)
            m_pay = mc5.selectbox("Payment Method", PAYMENT_METHODS)
            m_notes = mc6.text_input("Notes", placeholder="Optional details")

            if st.form_submit_button("Add Expense", type="primary"):
                if not m_merchant or m_amount <= 0:
                    st.error("Please enter a merchant name and an amount greater than 0.")
                else:
                    add_expense(user_id, m_date.isoformat(), m_merchant, m_cat, m_amount, m_pay, m_notes, "Manual")
                    check_budget_alerts(user_id, m_cat, m_date.isoformat()[:7])
                    st.toast(f"Added ₹{m_amount:,.2f} at {m_merchant}")
                    st.rerun()


# ========================== TAB 2: STATEMENT IMPORT ========================
with tab_stmt:
    st.subheader("Bank / Credit Card Statement Bulk Import (CSV or PDF)")
    stmt_file = st.file_uploader(
        "Upload a bank statement (.csv or .pdf)",
        type=["csv", "pdf"],
        key="statement_uploader",
    )

    if stmt_file is not None:
        is_pdf = stmt_file.name.lower().endswith(".pdf")

        if is_pdf:
            if st.button("Extract All Expenses from PDF Statement", type="primary"):
                if not api_key:
                    st.error("Service configuration error: missing API key.")
                else:
                    with st.spinner("Reading PDF statement and extracting all debit transactions..."):
                        try:
                            txns = extract_statement_pdf(api_key, model_id, stmt_file.getvalue())
                            st.session_state.pending_statement_rows = [
                                {
                                    "Save": True,
                                    "Date": parse_iso_date(t.date),
                                    "Merchant": t.merchant,
                                    "Category": t.category,
                                    "Amount": float(t.amount),
                                    "Payment Method": t.payment_method,
                                    "Notes": t.notes,
                                }
                                for t in txns
                            ]
                            st.success(f"Extracted {len(st.session_state.pending_statement_rows)} transactions.")
                        except Exception as e:
                            st.error(f"PDF extraction failed: {e}")
        else:
            try:
                raw_csv = pd.read_csv(stmt_file)
                st.caption(f"Loaded **{len(raw_csv)} rows** from `{stmt_file.name}`. Map your columns below:")
                cols = raw_csv.columns.tolist()

                def guess_col(keywords):
                    for idx, c in enumerate(cols):
                        if any(k in c.lower() for k in keywords):
                            return idx
                    return 0

                m1, m2, m3 = st.columns(3)
                date_col = m1.selectbox("Date Column", cols, index=guess_col(["date", "txn", "value"]))
                desc_col = m2.selectbox("Description / Narration", cols, index=guess_col(["desc", "narr", "partic", "merchant", "remark"]))
                amt_col = m3.selectbox("Debit / Amount Column", cols, index=guess_col(["debit", "withdraw", "dr", "amount"]))

                use_ai_cat = st.checkbox(
                    "Auto-clean merchant names & categorize with Gemini AI",
                    value=bool(api_key),
                )

                if st.button("Parse CSV Statement", type="primary"):
                    parsed_rows = []
                    for i, r in raw_csv.iterrows():
                        raw_amt = str(r[amt_col]).replace(",", "").replace("₹", "").strip()
                        try:
                            val = float(raw_amt)
                        except ValueError:
                            continue
                        if val <= 0:
                            continue
                        dt_parsed = pd.to_datetime(r[date_col], errors="coerce", dayfirst=True)
                        d_val = dt_parsed.date() if pd.notna(dt_parsed) else dt.date.today()
                        desc_val = str(r[desc_col]).strip()
                        parsed_rows.append(
                            {
                                "row_index": len(parsed_rows),
                                "date": d_val,
                                "description": desc_val,
                                "amount": val,
                            }
                        )

                    ai_map = {}
                    if use_ai_cat and api_key and parsed_rows:
                        with st.spinner(f"Categorizing {len(parsed_rows)} transactions with Gemini..."):
                            for start in range(0, len(parsed_rows), 40):
                                chunk = parsed_rows[start : start + 40]
                                try:
                                    ai_map.update(categorize_csv_rows(api_key, model_id, chunk))
                                except Exception as e:
                                    st.warning(f"AI categorization skipped for rows {start}-{start+len(chunk)}: {e}")

                    st.session_state.pending_statement_rows = []
                    for r in parsed_rows:
                        ai_item = ai_map.get(r["row_index"])
                        st.session_state.pending_statement_rows.append(
                            {
                                "Save": True,
                                "Date": r["date"],
                                "Merchant": ai_item.merchant if ai_item else r["description"][:40],
                                "Category": ai_item.category if ai_item else "Other",
                                "Amount": r["amount"],
                                "Payment Method": ai_item.payment_method if ai_item else "Net Banking",
                                "Notes": r["description"][:80],
                            }
                        )
                    st.success(f"Prepared {len(st.session_state.pending_statement_rows)} debit transactions for review.")
            except Exception as e:
                st.error(f"Could not read CSV file: {e}")

    if st.session_state.pending_statement_rows:
        st.divider()
        st.markdown("#### Review Statement Transactions Before Saving")
        stmt_review_df = pd.DataFrame(st.session_state.pending_statement_rows)
        edited_stmt = st.data_editor(
            stmt_review_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Save": st.column_config.CheckboxColumn("Import?", default=True),
                "Date": st.column_config.DateColumn("Date"),
                "Category": st.column_config.SelectboxColumn("Category", options=CATEGORIES),
                "Amount": st.column_config.NumberColumn("Amount (₹)", min_value=0.0, format="₹%.2f"),
                "Payment Method": st.column_config.SelectboxColumn("Payment", options=PAYMENT_METHODS),
            },
        )
        sb1, sb2 = st.columns([1.2, 4])
        if sb1.button("Import Selected", type="primary", use_container_width=True):
            to_import = edited_stmt[edited_stmt["Save"] == True]
            for _, row in to_import.iterrows():
                add_expense(
                    user_id=user_id,
                    date_str=str(row["Date"]),
                    merchant=row["Merchant"],
                    category=row["Category"],
                    amount=row["Amount"],
                    payment_method=row["Payment Method"],
                    notes=row["Notes"],
                    source="Statement Import",
                )
            st.session_state.pending_statement_rows = []
            st.toast(f"Imported {len(to_import)} statement transactions!")
            st.rerun()
        if sb2.button("Clear Preview"):
            st.session_state.pending_statement_rows = []
            st.rerun()


# ========================== TAB 3: DASHBOARD ===============================
with tab_dash:
    df = load_expenses(user_id)
    budgets = load_budgets(user_id)

    if df.empty:
        st.info("No expenses recorded yet. Scan a receipt, import a statement, or click Load Demo in the sidebar.")
    else:
        today = dt.date.today()
        period_options = [
            "All Time",
            "Daily",
            "Weekly",
            "Monthly",
            "Quarterly",
            "Half-Yearly",
            "Yearly",
            "Custom Range",
        ]

        f1, f2, f3 = st.columns([1.3, 2, 1.5])
        sel_period = f1.selectbox("Time Period", period_options, index=0)
        sel_cats = f2.multiselect("Filter Categories", sorted(df["category"].unique().tolist()))
        search_q = f3.text_input("Search Merchant / Notes", placeholder="Type to filter...")

        start_date = None
        end_date = None

        if sel_period == "Daily":
            d_col, _ = st.columns([1.3, 3.5])
            picked_day = d_col.date_input("Select Date", value=today)
            start_date = picked_day
            end_date = picked_day
        elif sel_period == "Weekly":
            start_date = today - dt.timedelta(days=6)
            end_date = today
        elif sel_period == "Monthly":
            start_date = today - dt.timedelta(days=29)
            end_date = today
        elif sel_period == "Quarterly":
            start_date = today - dt.timedelta(days=89)
            end_date = today
        elif sel_period == "Half-Yearly":
            start_date = today - dt.timedelta(days=179)
            end_date = today
        elif sel_period == "Yearly":
            start_date = today - dt.timedelta(days=364)
            end_date = today
        elif sel_period == "Custom Range":
            c_start, c_end, _ = st.columns([1.2, 1.2, 2.4])
            min_dt = df["date"].min()
            max_dt = max(df["date"].max(), today)
            start_date = c_start.date_input("Start Date", value=min_dt, max_value=max_dt)
            end_date = c_end.date_input("End Date", value=max_dt, min_value=start_date)

        fdf = df.copy()
        if start_date is not None and end_date is not None:
            fdf = fdf[(fdf["date"] >= start_date) & (fdf["date"] <= end_date)]
            st.caption(f"Showing expenses from **{start_date}** to **{end_date}**")

        if sel_cats:
            fdf = fdf[fdf["category"].isin(sel_cats)]
        if search_q:
            mask = fdf["merchant"].str.contains(search_q, case=False, na=False) | fdf["notes"].str.contains(
                search_q, case=False, na=False
            )
            fdf = fdf[mask]

        if fdf.empty:
            st.info("No expenses match the selected date range and filters.")
        else:
            total_spent = fdf["amount"].sum()
            tx_count = len(fdf)
            avg_tx = total_spent / tx_count if tx_count else 0.0
            overall_budget = budgets.get("__OVERALL__", 0.0)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Spent", f"₹{total_spent:,.2f}")
            if overall_budget > 0 and sel_period == "Monthly":
                rem = overall_budget - total_spent
                k2.metric(
                    "Budget Remaining",
                    f"₹{rem:,.2f}",
                    delta=f"{(rem / overall_budget) * 100:.1f}% left",
                    delta_color="normal" if rem >= 0 else "inverse",
                )
            else:
                k2.metric("Overall Budget", "Not Set" if overall_budget == 0 else f"₹{overall_budget:,.0f}/mo")
            k3.metric("Transactions", f"{tx_count}")
            k4.metric("Avg. Transaction", f"₹{avg_tx:,.2f}")

            ch1, ch2 = st.columns(2)
            with ch1:
                cat_sum = fdf.groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
                fig_pie = px.pie(cat_sum, names="category", values="amount", hole=0.52, title="Spending by Category")
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                fig_pie.update_layout(showlegend=False, margin=dict(t=40, b=10, l=10, r=10))
                st.plotly_chart(fig_pie, use_container_width=True)

            with ch2:
                trend_df = fdf.groupby("date", as_index=False)["amount"].sum().sort_values("date")
                fig_bar = px.bar(
                    trend_df,
                    x="date",
                    y="amount",
                    title="Daily Spending Trend",
                    labels={"date": "Date", "amount": "Amount (₹)"},
                )
                fig_bar.update_layout(margin=dict(t=40, b=10, l=10, r=10))
                st.plotly_chart(fig_bar, use_container_width=True)

            st.divider()
            lh1, lh2 = st.columns([3, 1])
            lh1.markdown("#### Expense Ledger (Inline Edit / Delete)")
            csv_data = fdf.to_csv(index=False).encode("utf-8")
            file_tag = sel_period.lower().replace(" ", "_")
            lh2.download_button(
                "Export Filtered CSV",
                data=csv_data,
                file_name=f"spendlens_{file_tag}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.info(
                "Cross-Check Reminder: AI extraction can occasionally misread amounts, dates, or miss entries "
                "from PDFs and screenshots. Please verify your uploaded transactions against your original "
                "receipt or bank statement, edit or delete any incorrect rows below, and add any missed "
                "entries manually under the AI Receipt Scanner tab."
            )

            edit_df = fdf.copy()
            edit_df.insert(0, "Delete", False)
            edited_ledger = st.data_editor(
                edit_df,
                use_container_width=True,
                hide_index=True,
                disabled=["id", "source"],
                column_config={
                    "Delete": st.column_config.CheckboxColumn("Del?"),
                    "date": st.column_config.DateColumn("Date"),
                    "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES),
                    "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
                    "payment_method": st.column_config.SelectboxColumn("Payment", options=PAYMENT_METHODS),
                },
            )
            if st.button("Apply Ledger Changes"):
                del_ids = edited_ledger[edited_ledger["Delete"] == True]["id"].tolist()
                delete_expenses(user_id, del_ids)
                for _, r in edited_ledger[edited_ledger["Delete"] == False].iterrows():
                    update_expense(
                        user_id,
                        r["id"],
                        r["date"],
                        r["merchant"],
                        r["category"],
                        r["amount"],
                        r["payment_method"],
                        r["notes"],
                    )
                st.toast("Ledger updated!")
                st.rerun()


# ========================== TAB 4: BUDGETS =================================
with tab_budgets:
    st.subheader("Monthly Budget Limits")
    budgets = load_budgets(user_id)
    df = load_expenses(user_id)
    cur_month = dt.date.today().strftime("%Y-%m")
    if not df.empty:
        df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
        month_df = df[df["month"] == cur_month]
    else:
        month_df = pd.DataFrame(columns=["category", "amount"])

    with st.expander("Configure Monthly Caps", expanded=not bool(budgets)):
        with st.form("budget_form"):
            overall_val = st.number_input(
                "Overall Monthly Budget (₹) — set 0 to disable",
                min_value=0.0,
                step=1000.0,
                value=float(budgets.get("__OVERALL__", 0.0)),
            )
            st.markdown("**Per-Category Monthly Caps (₹)**")
            cat_inputs = {}
            cols = st.columns(3)
            for idx, cat in enumerate(CATEGORIES):
                cat_inputs[cat] = cols[idx % 3].number_input(
                    cat, min_value=0.0, step=500.0, value=float(budgets.get(cat, 0.0)), key=f"b_{cat}"
                )
            if st.form_submit_button("Save Budgets", type="primary"):
                save_budget(user_id, "__OVERALL__", overall_val)
                for cat, val in cat_inputs.items():
                    save_budget(user_id, cat, val)
                st.toast("Monthly budgets saved!")
                st.rerun()

    st.markdown(f"#### Current Month Progress (`{cur_month}`)")
    if not budgets:
        st.info("No budgets configured yet. Open **Configure Monthly Caps** above to set limits.")
    else:
        if "__OVERALL__" in budgets:
            spent = month_df["amount"].sum() if not month_df.empty else 0.0
            lim = budgets["__OVERALL__"]
            pct = min(spent / lim, 1.0) if lim > 0 else 0.0
            status = "Over Budget" if spent > lim else ("Near Limit" if pct >= 0.75 else "Healthy")
            st.markdown(f"**Overall Monthly Budget** — ₹{spent:,.0f} / ₹{lim:,.0f} ({spent / lim * 100:.1f}%) | {status}")
            st.progress(pct)
            st.divider()

        cat_budgets = {k: v for k, v in budgets.items() if k != "__OVERALL__"}
        if cat_budgets:
            rows = []
            for cat, lim in cat_budgets.items():
                spent = month_df[month_df["category"] == cat]["amount"].sum() if not month_df.empty else 0.0
                pct = min(spent / lim, 1.0) if lim > 0 else 0.0
                status = "Over Budget" if spent > lim else ("Watch" if pct >= 0.75 else "Good")
                st.markdown(f"**{cat}** — ₹{spent:,.0f} / ₹{lim:,.0f} ({spent / lim * 100:.1f}%) | {status}")
                st.progress(pct)
                rows.append({"Category": cat, "Spent": spent, "Budget": lim})

            bdf = pd.DataFrame(rows)
            fig_b = px.bar(
                bdf.melt(id_vars="Category", value_vars=["Spent", "Budget"], var_name="Type", value_name="Amount"),
                x="Category",
                y="Amount",
                color="Type",
                barmode="group",
                title="Budget vs. Actual Spending",
            )
            st.plotly_chart(fig_b, use_container_width=True)


# ========================== TAB 5: RECURRING ===============================
with tab_rec:
    st.subheader("Recurring Expenses & Subscriptions")
    rec_df = load_recurring(user_id)

    if not rec_df.empty:
        active_rec = rec_df[rec_df["active"] == 1]
        mult = {"Weekly": 4.33, "Monthly": 1.0, "Quarterly": 1 / 3, "Yearly": 1 / 12}
        monthly_commit = sum(r["amount"] * mult.get(r["frequency"], 1.0) for _, r in active_rec.iterrows())
        upcoming_7 = active_rec[active_rec["next_due_date"] <= dt.date.today() + dt.timedelta(days=7)]

        rk1, rk2, rk3 = st.columns(3)
        rk1.metric("Monthly Commitment", f"₹{monthly_commit:,.2f}")
        rk2.metric("Active Recurring", f"{len(active_rec)}")
        rk3.metric("Due Within 7 Days", f"{len(upcoming_7)}")

    with st.expander("Add Recurring Expense"):
        with st.form("add_recurring_form", clear_on_submit=True):
            rc1, rc2, rc3 = st.columns(3)
            r_merchant = rc1.text_input("Name / Merchant", placeholder="e.g., Netflix, Rent")
            r_amount = rc2.number_input("Amount (₹)", min_value=0.0, step=50.0)
            r_freq = rc3.selectbox("Frequency", FREQUENCIES, index=1)

            rc4, rc5, rc6 = st.columns(3)
            r_cat = rc4.selectbox("Category", CATEGORIES, key="rec_cat")
            r_pay = rc5.selectbox("Payment Method", PAYMENT_METHODS, key="rec_pay")
            r_due = rc6.date_input("Next Due Date", value=dt.date.today())

            if st.form_submit_button("Save Recurring Rule", type="primary"):
                if not r_merchant or r_amount <= 0:
                    st.error("Enter a valid name and amount.")
                else:
                    add_recurring(user_id, r_merchant, r_cat, r_amount, r_pay, r_freq, r_due.isoformat())
                    st.toast(f"Added recurring: {r_merchant}")
                    st.rerun()

    if rec_df.empty:
        st.info("No recurring expenses set up yet.")
    else:
        for _, row in rec_df.iterrows():
            is_due = row["active"] == 1 and row["next_due_date"] <= dt.date.today()
            with st.container(border=True):
                c1, c2, c3, c4, c5 = st.columns([2.5, 1.5, 1.5, 1, 1])
                badge = "DUE" if is_due else ("Active" if row["active"] else "Paused")
                c1.markdown(f"**{row['merchant']}** | {row['category']}  \n`{row['frequency']}` | {badge}")
                c2.markdown(f"**₹{row['amount']:,.2f}**  \n{row['payment_method']}")
                c3.markdown(f"Next Due:  \n**{row['next_due_date']}**")
                if c4.button("Log Now", key=f"log_{row['id']}", type="primary" if is_due else "secondary"):
                    log_recurring_item(user_id, row)
                    st.toast(f"Logged {row['merchant']}!")
                    st.rerun()
                with c5:
                    if st.button("Pause" if row["active"] else "Resume", key=f"tog_{row['id']}"):
                        toggle_recurring_active(user_id, row["id"], row["active"])
                        st.rerun()
                    if st.button("Delete", key=f"del_{row['id']}"):
                        delete_recurring(user_id, row["id"])
                        st.rerun()


# ========================== TAB 6: ASK AI (Q&A) ============================
with tab_qa:
    st.subheader("Ask AI About Your Spending")
    st.caption("Ask natural-language questions over your expenses, budgets, and recurring commitments.")

    q_cols = st.columns(3)
    quick_prompts = [
        "How much did I spend on food this month?",
        "What are my top 3 largest expenses?",
        "Which categories are over or close to budget?",
    ]
    selected_quick = None
    for idx, qp in enumerate(quick_prompts):
        if q_cols[idx].button(qp, use_container_width=True):
            selected_quick = qp

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask anything about your finances...") or selected_quick

    if user_q:
        if not api_key:
            st.error("Service configuration error: missing API key.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing your spending data..."):
                    try:
                        reply = answer_spending_question(
                            api_key=api_key,
                            model_id=model_id,
                            question=user_q,
                            expenses_df=load_expenses(user_id),
                            budgets=load_budgets(user_id),
                            recurring_df=load_recurring(user_id),
                            history=st.session_state.chat_history[:-1],
                        )
                    except Exception as e:
                        reply = f"Error answering question: {e}"
                    st.markdown(reply)

            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            if selected_quick:
                st.rerun()
