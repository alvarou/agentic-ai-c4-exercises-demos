# Munder Difflin Multi-Agent System — Workflow Diagram

## Architecture Overview (4 Agents)

```mermaid
flowchart TD
    User["Customer Request + Request Date"] --> Orch["MunderDifflinOrchestrator\n(Coordinator Agent)"]

    Orch -->|"1. check_and_prepare_inventory(items, req_date, deadline)"| Inv["InventoryRestockAgent\n(inventory_agent)"]
    Orch -->|"2. generate_customer_quote(fulfillable_items, context)"| Quote["QuotingAgent\n(quoting_agent)"]
    Orch -->|"3. finalize_order_sales(fulfillable_items, req_date, discount)"| Fulfill["FulfillmentAgent\n(fulfillment_agent)"]

    Inv --> T1["lookup_catalog_items"]
    Inv --> T2["check_inventory_status"]
    Inv --> T3["evaluate_and_restock"]

    Quote --> T4["get_historical_quotes"]
    Quote --> T5["calculate_quote"]

    Fulfill --> T6["process_sale"]

    T1 --> Catalog[("paper_supplies\n(46 catalog items)")]
    T2 --> DB[("SQLite: munder_difflin.db\ntransactions, inventory,\nquotes, quote_requests")]
    T3 --> DB
    T4 --> DB
    T5 --> Catalog
    T6 --> DB
```

## Request Execution Sequence

```mermaid
sequenceDiagram
    participant C as Customer / Harness
    participant O as Orchestrator
    participant I as InventoryRestockAgent
    participant Q as QuotingAgent
    participant F as FulfillmentAgent
    participant DB as SQLite DB

    C->>O: Request text + (Date of request: YYYY-MM-DD)
    O->>I: check_and_prepare_inventory(items, req_date, deadline)
    I->>I: lookup_catalog_items() -> exact names or NOT_IN_CATALOG
    I->>DB: check_inventory_status() -> stock as of req_date
    I->>DB: evaluate_and_restock() - check lead time and cash, insert stock_orders if feasible
    I-->>O: fulfillable_items + unavailable_items (with reasons)

    alt Has fulfillable items
        O->>Q: generate_customer_quote(fulfillable_items, context)
        Q->>DB: get_historical_quotes()
        Q->>Q: calculate_quote() -> subtotal, tiered bulk discount, final_total
        Q-->>O: Itemized quote + discount_rate

        O->>F: finalize_order_sales(fulfillable_items, req_date, discount_rate)
        F->>DB: process_sale() -> verify stock, insert sales transactions
        F-->>O: Sales confirmation
    end

    O-->>C: Customer-facing response (confirmed items, quote, & unavailable explanations)
```
