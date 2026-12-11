import pandas as pd
import numpy as np
import os
import re
import time
import json
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine
from smolagents import ToolCallingAgent, OpenAIServerModel, tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Create an SQLite database
db_engine = create_engine(f"sqlite:///{os.path.join(BASE_DIR, 'munder_difflin.db')}")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv(os.path.join(BASE_DIR, "quote_requests.csv"))
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv(os.path.join(BASE_DIR, "quotes.csv"))
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.
dotenv.load_dotenv()

model = OpenAIServerModel(
    model_id="gpt-4o-mini",
    api_key=os.getenv("UDACITY_OPENAI_API_KEY"),
    api_base="https://openai.vocareum.com/v1",
)

CATALOG_BY_NAME: Dict[str, Dict] = {item["item_name"]: item for item in paper_supplies}

# Explicit synonym hints for common informal phrasing in customer requests
ITEM_ALIASES: Dict[str, str] = {
    "a4 glossy paper": "Glossy paper",
    "glossy a4 paper": "Glossy paper",
    "a3 glossy paper": "Glossy paper",
    "a4 matte paper": "Matte paper",
    "matte a3 paper": "Matte paper",
    "a3 matte paper": "Matte paper",
    "a4 paper": "A4 paper",
    "a4 white paper": "A4 paper",
    "a4 white printer paper": "A4 paper",
    "a4 printer paper": "A4 paper",
    "a4 size printer paper": "A4 paper",
    "a4 printing paper": "A4 paper",
    "a4 recycled paper": "Recycled paper",
    "a3 paper": "Poster paper",
    "a3 colored paper": "Colored paper",
    "a5 colored paper": "Colored paper",
    "standard printer paper": "Standard copy paper",
    "standard printing paper": "Standard copy paper",
    "white printer paper": "Standard copy paper",
    "printer paper": "Standard copy paper",
    "heavy cardstock": "Cardstock",
    "heavyweight cardstock": "250 gsm cardstock",
    "recycled cardstock": "Cardstock",
    "colorful cardstock": "Cardstock",
    "poster board": "Large poster paper (24x36 inches)",
    "poster boards": "Large poster paper (24x36 inches)",
    "posters": "Poster paper",
    "colorful poster paper": "Poster paper",
    "streamers": "Party streamers",
    "roll of streamers": "Party streamers",
    "washi tape": "Decorative adhesive tape (washi tape)",
    "decorative washi tape": "Decorative adhesive tape (washi tape)",
    "table napkins": "Paper napkins",
    "kraft paper envelopes": "Envelopes",
    "100% recycled kraft paper envelopes": "Envelopes",
}


def _match_catalog_item(query: str) -> Union[Dict, None]:
    """Match an informal customer item description to an exact paper_supplies entry."""
    cleaned = re.sub(r"\([^)]*\)", "", query).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)

    # 1. Exact case-insensitive match
    for item in paper_supplies:
        if item["item_name"].lower() == query.strip().lower() or item["item_name"].lower() == cleaned:
            return item

    # 2. Alias table match
    for alias, target in ITEM_ALIASES.items():
        if alias in query.lower() or alias in cleaned:
            return CATALOG_BY_NAME[target]

    # 3. Token overlap fallback against catalog names (excluding generic words)
    stop_words = {"paper", "sheets", "sheet", "rolls", "roll", "packs", "pack", "packets", "reams", "ream", "of", "in", "for", "assorted", "colors", "color", "colorful", "white", "biodegradable", "high-quality", "high", "quality", "sturdy"}
    q_tokens = set(re.findall(r"[a-z0-9]+", cleaned)) - stop_words
    if not q_tokens:
        return None

    best_item = None
    best_score = 0.0
    for item in paper_supplies:
        c_tokens = set(re.findall(r"[a-z0-9]+", item["item_name"].lower())) - stop_words
        if not c_tokens:
            continue
        overlap = len(q_tokens & c_tokens)
        if overlap > 0:
            score = overlap / max(len(c_tokens), 1)
            if score > best_score:
                best_score = score
                best_item = item

    return best_item if best_score >= 0.5 else None


def _ensure_inventory_row(item_name: str) -> None:
    """Ensure an item exists in the inventory table so generate_financial_report() values it."""
    existing = pd.read_sql(
        "SELECT 1 FROM inventory WHERE item_name = :name",
        db_engine,
        params={"name": item_name},
    )
    if existing.empty and item_name in CATALOG_BY_NAME:
        item = CATALOG_BY_NAME[item_name]
        pd.DataFrame([{
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": 0,
            "min_stock_level": 50,
        }]).to_sql("inventory", db_engine, if_exists="append", index=False)


def _normalize_date(date_str: str) -> str:
    """Normalize ISO datetime/date strings to YYYY-MM-DD for consistent SQLite comparisons."""
    return str(date_str).strip().split("T")[0][:10]


# Tools for inventory agent

@tool
def lookup_catalog_items(item_queries: List[str]) -> str:
    """
    Map informal customer item descriptions to exact Munder Difflin catalog item names and unit prices.

    Args:
        item_queries (List[str]): List of item descriptions from the customer request.

    Returns:
        str: JSON string mapping each query to matched catalog item details or NOT_IN_CATALOG.
    """
    results = []
    for query in item_queries:
        matched = _match_catalog_item(query)
        if matched:
            results.append({
                "query": query,
                "status": "MATCHED",
                "item_name": matched["item_name"],
                "category": matched["category"],
                "unit_price": matched["unit_price"],
            })
        else:
            results.append({
                "query": query,
                "status": "NOT_IN_CATALOG",
                "item_name": None,
                "reason": "Item is not carried in Munder Difflin's catalog.",
            })
    return json.dumps(results, indent=2)


@tool
def check_inventory_status(item_names: List[str], as_of_date: str) -> str:
    """
    Check current stock levels and minimum reorder thresholds for exact catalog item names as of a date.

    Args:
        item_names (List[str]): Exact item names from the Munder Difflin catalog.
        as_of_date (str): Date in YYYY-MM-DD format.

    Returns:
        str: JSON string with current_stock, min_stock_level, unit_price, and needs_restock per item.
    """
    date_norm = _normalize_date(as_of_date)
    inv_df = pd.read_sql("SELECT item_name, min_stock_level FROM inventory", db_engine)
    min_levels = dict(zip(inv_df["item_name"], inv_df["min_stock_level"]))

    statuses = []
    for name in item_names:
        if name not in CATALOG_BY_NAME:
            statuses.append({"item_name": name, "error": "Unknown catalog item"})
            continue
        stock_df = get_stock_level(name, date_norm)
        current_stock = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0
        min_level = int(min_levels.get(name, 50))
        statuses.append({
            "item_name": name,
            "current_stock": current_stock,
            "min_stock_level": min_level,
            "unit_price": CATALOG_BY_NAME[name]["unit_price"],
            "needs_restock": current_stock < min_level,
        })
    return json.dumps(statuses, indent=2)


@tool
def evaluate_and_restock(
    item_name: str,
    quantity_needed: int,
    request_date: str,
    delivery_deadline: str,
) -> str:
    """
    Evaluate whether an item has enough stock for an order and place a supplier restock order if needed and feasible.

    Args:
        item_name (str): Exact catalog item name.
        quantity_needed (int): Units requested by the customer.
        request_date (str): Request date in YYYY-MM-DD format.
        delivery_deadline (str): Customer's required delivery date in YYYY-MM-DD format (empty string if none).

    Returns:
        str: JSON string describing stock availability, any supplier restock placed, and whether the order is fulfillable by the deadline.
    """
    if item_name not in CATALOG_BY_NAME:
        return json.dumps({"item_name": item_name, "fulfillable": False, "reason": "Item not in catalog."})

    req_date = _normalize_date(request_date)
    deadline = _normalize_date(delivery_deadline) if delivery_deadline else ""
    unit_price = CATALOG_BY_NAME[item_name]["unit_price"]

    stock_df = get_stock_level(item_name, req_date)
    current_stock = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0

    inv_df = pd.read_sql(
        "SELECT min_stock_level FROM inventory WHERE item_name = :name",
        db_engine,
        params={"name": item_name},
    )
    min_level = int(inv_df["min_stock_level"].iloc[0]) if not inv_df.empty else 50

    if current_stock >= quantity_needed:
        post_sale_stock = current_stock - quantity_needed
        restock_note = "In-stock; no restock needed for this order."
        if post_sale_stock < min_level:
            topup_qty = (min_level - post_sale_stock) + 100
            topup_cost = round(topup_qty * unit_price, 2)
            cash = get_cash_balance(req_date)
            if cash >= topup_cost:
                _ensure_inventory_row(item_name)
                create_transaction(item_name, "stock_orders", topup_qty, topup_cost, req_date)
                restock_note = f"In-stock; placed proactive replenishment order of {topup_qty} units."
        return json.dumps({
            "item_name": item_name,
            "fulfillable": True,
            "current_stock": current_stock,
            "quantity_needed": quantity_needed,
            "restocked_units": 0,
            "note": restock_note,
        })

    # Need supplier restock to cover shortfall
    shortfall = quantity_needed - current_stock
    order_qty = shortfall + 100  # Replenish buffer above shortfall
    est_delivery = get_supplier_delivery_date(req_date, order_qty)

    if deadline and est_delivery > deadline:
        return json.dumps({
            "item_name": item_name,
            "fulfillable": False,
            "current_stock": current_stock,
            "quantity_needed": quantity_needed,
            "estimated_supplier_delivery": est_delivery,
            "customer_deadline": deadline,
            "reason": f"Insufficient stock ({current_stock} available, {quantity_needed} needed) and supplier restock would arrive on {est_delivery}, after the {deadline} deadline.",
        })

    order_cost = round(order_qty * unit_price, 2)
    cash = get_cash_balance(req_date)
    if cash < order_cost:
        return json.dumps({
            "item_name": item_name,
            "fulfillable": False,
            "current_stock": current_stock,
            "quantity_needed": quantity_needed,
            "reason": f"Insufficient funds to restock {order_qty} units.",
        })

    _ensure_inventory_row(item_name)
    tx_id = create_transaction(item_name, "stock_orders", order_qty, order_cost, req_date)
    return json.dumps({
        "item_name": item_name,
        "fulfillable": True,
        "current_stock_before": current_stock,
        "restocked_units": order_qty,
        "restock_transaction_id": tx_id,
        "estimated_supplier_delivery": est_delivery,
        "note": f"Restocked {order_qty} units (arriving {est_delivery}) to fulfill order.",
    })


# Tools for quoting agent

@tool
def get_historical_quotes(search_terms: List[str]) -> str:
    """
    Search historical quotes matching any of the provided keywords for pricing reference.

    Args:
        search_terms (List[str]): Keywords such as item types, event types, or job roles.

    Returns:
        str: JSON string of up to 5 valid historical quotes.
    """
    matches = search_quote_history(search_terms, limit=5)
    valid = [m for m in matches if m.get("total_amount", -1) != -1]
    return json.dumps(valid, indent=2)


@tool
def calculate_quote(items_json: str) -> str:
    """
    Calculate an itemized quote with tiered bulk discounts for exact catalog items.

    Args:
        items_json (str): JSON list of objects with keys 'item_name' (str) and 'quantity' (int).

    Returns:
        str: JSON string with itemized line totals, subtotal, discount percentage, discount amount, and final total.
    """
    try:
        items = json.loads(items_json)
    except Exception as e:
        return json.dumps({"error": f"Invalid items_json: {e}"})

    line_items = []
    subtotal = 0.0
    total_units = 0

    for entry in items:
        name = entry.get("item_name")
        qty = int(entry.get("quantity", 0))
        if name not in CATALOG_BY_NAME or qty <= 0:
            continue
        unit_price = CATALOG_BY_NAME[name]["unit_price"]
        line_total = round(qty * unit_price, 2)
        subtotal += line_total
        total_units += qty
        line_items.append({
            "item_name": name,
            "quantity": qty,
            "unit_price": unit_price,
            "line_total": line_total,
        })

    if total_units >= 2000 or subtotal >= 500:
        discount_rate = 0.15
    elif total_units >= 500 or subtotal >= 100:
        discount_rate = 0.10
    elif total_units >= 200 or subtotal >= 50:
        discount_rate = 0.05
    else:
        discount_rate = 0.0

    discount_amount = round(subtotal * discount_rate, 2)
    final_total = round(subtotal - discount_amount, 2)

    return json.dumps({
        "line_items": line_items,
        "total_units": total_units,
        "subtotal": round(subtotal, 2),
        "discount_rate": discount_rate,
        "discount_percent": int(discount_rate * 100),
        "discount_amount": discount_amount,
        "final_total": final_total,
    }, indent=2)


# Tools for ordering agent

@tool
def process_sale(items_json: str, request_date: str, discount_rate: float = 0.0) -> str:
    """
    Record customer sales transactions in the database for fulfillable items with sufficient stock.

    Args:
        items_json (str): JSON list of objects with keys 'item_name' (str) and 'quantity' (int).
        request_date (str): Sale date in YYYY-MM-DD format.
        discount_rate (float): Discount fraction between 0.0 and 0.5 applied to the order.

    Returns:
        str: JSON string listing recorded sales transactions and any skipped items.
    """
    try:
        items = json.loads(items_json)
    except Exception as e:
        return json.dumps({"error": f"Invalid items_json: {e}"})

    req_date = _normalize_date(request_date)
    discount_rate = max(0.0, min(float(discount_rate), 0.5))
    recorded = []
    skipped = []

    for entry in items:
        name = entry.get("item_name")
        qty = int(entry.get("quantity", 0))
        if name not in CATALOG_BY_NAME or qty <= 0:
            skipped.append({"item_name": name, "quantity": qty, "reason": "Invalid item or quantity"})
            continue

        stock_df = get_stock_level(name, req_date)
        available = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0
        if available < qty:
            skipped.append({
                "item_name": name,
                "quantity": qty,
                "available": available,
                "reason": "Insufficient stock at sale time",
            })
            continue

        unit_price = CATALOG_BY_NAME[name]["unit_price"]
        line_price = round(qty * unit_price * (1.0 - discount_rate), 2)
        tx_id = create_transaction(name, "sales", qty, line_price, req_date)
        recorded.append({
            "transaction_id": tx_id,
            "item_name": name,
            "quantity": qty,
            "sale_price": line_price,
            "date": req_date,
        })

    return json.dumps({
        "recorded_sales": recorded,
        "skipped_items": skipped,
        "total_sale_revenue": round(sum(r["sale_price"] for r in recorded), 2),
    }, indent=2)


# Set up your agents and create an orchestration agent that will manage them.

class InventoryRestockAgent(ToolCallingAgent):
    """Specialist agent for catalog matching, stock checks, and supplier restocking."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[lookup_catalog_items, check_inventory_status, evaluate_and_restock],
            model=model,
            name="inventory_agent",
            description="Maps requested items to catalog names, checks stock as of request date, and restocks from suppliers if needed and feasible before the deadline.",
            max_steps=8,
        )


class QuotingAgent(ToolCallingAgent):
    """Specialist agent for historical quote lookup and bulk-discounted pricing."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[get_historical_quotes, calculate_quote],
            model=model,
            name="quoting_agent",
            description="Looks up historical quotes and calculates itemized quotes with tiered bulk discounts.",
            max_steps=6,
        )


class FulfillmentAgent(ToolCallingAgent):
    """Specialist agent for recording confirmed sales transactions."""

    def __init__(self, model: OpenAIServerModel):
        super().__init__(
            tools=[process_sale],
            model=model,
            name="fulfillment_agent",
            description="Processes and records sales transactions in the database for fulfillable items.",
            max_steps=6,
        )


class MunderDifflinOrchestrator(ToolCallingAgent):
    """Coordinator agent managing inventory, quoting, and fulfillment specialists."""

    def __init__(self, model: OpenAIServerModel):
        self.inventory_agent = InventoryRestockAgent(model)
        self.quoting_agent = QuotingAgent(model)
        self.fulfillment_agent = FulfillmentAgent(model)

        @tool
        def check_and_prepare_inventory(items_summary: str, request_date: str, delivery_deadline: str) -> str:
            """
            Delegate to the inventory specialist to match requested items to the catalog, check stock, and restock if feasible.

            Args:
                items_summary (str): Natural language list of requested items and quantities.
                request_date (str): Date of request in YYYY-MM-DD format.
                delivery_deadline (str): Requested delivery date in YYYY-MM-DD format (or empty string).

            Returns:
                str: Inventory and restocking assessment for each requested item.
            """
            return str(self.inventory_agent.run(
                f"Request Date: {request_date}\n"
                f"Delivery Deadline: {delivery_deadline or 'Not specified'}\n"
                f"Requested Items: {items_summary}\n\n"
                "Instructions:\n"
                "1. Call lookup_catalog_items with the requested item descriptions.\n"
                "2. For each MATCHED item, call check_inventory_status as of the Request Date.\n"
                "3. For each MATCHED item, call evaluate_and_restock with the exact item_name, quantity_needed, request_date, and delivery_deadline.\n"
                "4. Return a clear JSON/structured summary listing:\n"
                "   - fulfillable_items: exact item_name and quantity for items ready to fulfill\n"
                "   - unavailable_items: items that are NOT_IN_CATALOG or CANNOT_MEET_DEADLINE with exact reasons."
            ))

        @tool
        def generate_customer_quote(fulfillable_items_json: str, event_context: str) -> str:
            """
            Delegate to the quoting specialist to look up similar historical quotes and compute a bulk-discounted quote.

            Args:
                fulfillable_items_json (str): JSON list of {"item_name": str, "quantity": int} for fulfillable items.
                event_context (str): Short description of the customer's event/context for historical lookup.

            Returns:
                str: Itemized quote breakdown including discount_rate and final_total.
            """
            return str(self.quoting_agent.run(
                f"Fulfillable Items JSON: {fulfillable_items_json}\n"
                f"Context: {event_context}\n\n"
                "Instructions:\n"
                "1. Call get_historical_quotes with 1-2 relevant keywords from the items or context.\n"
                "2. Call calculate_quote with the exact Fulfillable Items JSON.\n"
                "3. Return the itemized pricing, discount_rate, discount_percent, and final_total."
            ))

        @tool
        def finalize_order_sales(fulfillable_items_json: str, request_date: str, discount_rate: float) -> str:
            """
            Delegate to the fulfillment specialist to record sales transactions for fulfillable items.

            Args:
                fulfillable_items_json (str): JSON list of {"item_name": str, "quantity": int} for fulfillable items.
                request_date (str): Date of request in YYYY-MM-DD format.
                discount_rate (float): Discount rate fraction from the quote (e.g., 0.10 for 10%).

            Returns:
                str: Confirmation of recorded sales transactions.
            """
            return str(self.fulfillment_agent.run(
                f"Items JSON: {fulfillable_items_json}\n"
                f"Request Date: {request_date}\n"
                f"Discount Rate: {discount_rate}\n\n"
                "Instructions:\n"
                "1. Call process_sale with the exact Items JSON, Request Date, and Discount Rate.\n"
                "2. Return the recorded sales confirmation."
            ))

        super().__init__(
            tools=[check_and_prepare_inventory, generate_customer_quote, finalize_order_sales],
            model=model,
            name="orchestrator",
            description="Coordinates Munder Difflin's inventory, quoting, and order fulfillment agents.",
            max_steps=8,
        )

    def handle_request(self, request_with_date: str) -> str:
        """Process a customer inquiry end-to-end and return a customer-facing response."""
        prompt = (
            f"Customer Inquiry:\n{request_with_date}\n\n"
            "Follow these steps strictly:\n"
            "1. Extract the request date (YYYY-MM-DD), the customer's delivery deadline (convert to YYYY-MM-DD if given), and all requested items & quantities.\n"
            "2. Call check_and_prepare_inventory to verify catalog matches, stock, and supplier restocking feasibility.\n"
            "3. If there are fulfillable items:\n"
            "   a. Call generate_customer_quote with the JSON list of fulfillable items.\n"
            "   b. Call finalize_order_sales with the same JSON list, the request_date, and the quote's discount_rate.\n"
            "4. Write a polite, clear, customer-facing response that:\n"
            "   - Confirms fulfilled items, itemized pricing, any bulk discount applied, and the total price.\n"
            "   - Transparently explains any items that could not be fulfilled (not carried in catalog or supplier delivery cannot meet the deadline).\n"
            "   - NEVER exposes internal company cash balances, profit margins, database IDs, or internal system errors."
        )
        return str(self.run(prompt))


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():

    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv(os.path.join(BASE_DIR, "quote_requests_sample.csv"))
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    orchestrator = MunderDifflinOrchestrator(model)

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        try:
            response = orchestrator.handle_request(request_with_date)
        except Exception as e:
            response = f"We apologize, we encountered an issue processing your request. Please contact our sales desk for assistance."
            print(f"ERROR processing request {idx+1}: {e}")

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv(os.path.join(BASE_DIR, "test_results.csv"), index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
