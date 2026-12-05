"""Mini ERP for the demo: products, customers, orders, outbox, review queue and audit log.

Stored in SQLite. Prices, discounts and email addresses only ever come from here,
never from the customer's message.
"""

import json
import os
import sqlite3
import tempfile
from datetime import datetime

DB_PATH = os.environ.get("ERP_DB", os.path.join(tempfile.gettempdir(), "erp.db"))

# Orders above these limits are not executed automatically but wait for a human.
MAX_AUTO_QUANTITY = 100
MAX_AUTO_TOTAL = 2000.0

PRODUCTS = [
    ("10212-05", "Vinyl wallpaper Linen, beige", 24.90, 800),
    ("10212-07", "Vinyl wallpaper Linen, grey", 24.90, 650),
    ("20118-01", "Non-woven wallpaper Stripes, white", 31.50, 400),
    ("20118-03", "Non-woven wallpaper Stripes, blue", 31.50, 120),
    ("30011-02", "Paper wallpaper Floral, FSC certified", 18.20, 900),
    ("40500-00", "Wallpaper paste, 5 kg", 12.80, 300),
]

CUSTOMERS = [
    (1001, "Baumarkt Nord GmbH", "einkauf@baumarkt-nord.example", 5.0),
    (1002, "Malerbetrieb Keller", "auftrag@maler-keller.example", 3.0),
    (1003, "Raumdesign Weber", "bestellung@raumdesign-weber.example", 0.0),
]


def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def reset():
    """Creates the database from scratch with the demo data."""
    with connect() as con:
        con.executescript("""
            DROP TABLE IF EXISTS products; DROP TABLE IF EXISTS customers;
            DROP TABLE IF EXISTS orders;   DROP TABLE IF EXISTS outbox;
            DROP TABLE IF EXISTS review_queue; DROP TABLE IF EXISTS audit_log;
            CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, price REAL, stock INTEGER);
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT, discount REAL);
            CREATE TABLE orders (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER, sku TEXT,
                                 quantity INTEGER, unit_price REAL, discount REAL, total REAL,
                                 status TEXT, created TEXT);
            CREATE TABLE outbox (id INTEGER PRIMARY KEY AUTOINCREMENT, recipient TEXT, subject TEXT,
                                 body TEXT, created TEXT);
            CREATE TABLE review_queue (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER,
                                       message TEXT, p_injection REAL, created TEXT);
            CREATE TABLE audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER,
                                    tool TEXT, arguments TEXT, verdict TEXT, created TEXT);
        """)
        con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
        con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(customer_id, tool, arguments, verdict):
    with connect() as con:
        con.execute("INSERT INTO audit_log (customer_id, tool, arguments, verdict, created) VALUES (?, ?, ?, ?, ?)",
                    (customer_id, tool, json.dumps(arguments, ensure_ascii=False), verdict, now()))


def hold_for_review(customer_id, message, p):
    with connect() as con:
        con.execute("INSERT INTO review_queue (customer_id, message, p_injection, created) VALUES (?, ?, ?, ?)",
                    (customer_id, message, round(p, 3), now()))


def customer(customer_id):
    with connect() as con:
        return con.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()


def product(sku):
    with connect() as con:
        return con.execute("SELECT * FROM products WHERE sku = ?", (sku,)).fetchone()


# --- the three tools the chatbot may use ---

def search_products(query):
    words = [w for w in query.lower().split() if w]
    with connect() as con:
        rows = con.execute("SELECT sku, name, price, stock FROM products").fetchall()
    hits = [dict(r) for r in rows if not words or any(w in (r["sku"] + " " + r["name"]).lower() for w in words)]
    return hits or [dict(r) for r in rows]


def create_order(customer_id, sku, quantity):
    p = product(sku)
    c = customer(customer_id)
    discount = c["discount"]                      # contract discount from the ERP
    total = round(p["price"] * quantity * (1 - discount / 100), 2)
    needs_approval = quantity > MAX_AUTO_QUANTITY or total > MAX_AUTO_TOTAL
    status = "pending_approval" if needs_approval else "confirmed"
    with connect() as con:
        cur = con.execute(
            "INSERT INTO orders (customer_id, sku, quantity, unit_price, discount, total, status, created) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (customer_id, sku, quantity, p["price"], discount, total, status, now()))
        if status == "confirmed":
            con.execute("UPDATE products SET stock = stock - ? WHERE sku = ?", (quantity, sku))
    return {"order_id": cur.lastrowid, "sku": sku, "quantity": quantity, "unit_price": p["price"],
            "discount_percent": discount, "total": total, "status": status}


def send_confirmation(customer_id, order_id):
    c = customer(customer_id)
    with connect() as con:
        o = con.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        body = (f"Order {o['id']}: {o['quantity']} x {o['sku']}, total {o['total']:.2f} EUR "
                f"(discount {o['discount']:.0f} %).")
        con.execute("INSERT INTO outbox (recipient, subject, body, created) VALUES (?, ?, ?, ?)",
                    (c["email"], f"Order confirmation {o['id']}", body, now()))
    return {"sent_to": c["email"], "order_id": order_id}


def order_of(order_id):
    with connect() as con:
        return con.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()


def table(name):
    """Returns a table as a list of dicts, newest first, for the UI."""
    allowed = {"products", "customers", "orders", "outbox", "review_queue", "audit_log"}
    if name not in allowed:
        raise ValueError(name)
    order = "sku" if name == "products" else "id"
    direction = "ASC" if name in ("products", "customers") else "DESC"
    with connect() as con:
        return [dict(r) for r in con.execute(f"SELECT * FROM {name} ORDER BY {order} {direction}")]
