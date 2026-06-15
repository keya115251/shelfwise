"""
Synthetic data generator for the FMCG Beverages AI Assistant assessment.

Generates 4 CSVs in ./data:
  - product_master.csv
  - store_master.csv
  - sales_promotions.csv
  - inventory.csv

Design notes:
  - 4 regions x 6-8 stores each = 30 stores, mixed formats
  - 15 products across 4 categories
  - 16 weeks of history (2024-01-01 to 2024-04-15)
  - Promotions are randomly scheduled per product/store with a visible
    uplift multiplier on units_sold (so the assistant has something
    meaningful to detect)
  - Inventory is derived from sales so opening/closing stock and
    stockout flags stay internally consistent
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta
import random

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_WEEKS = 16
START_DATE = date(2024, 1, 1)

# ---------------------------------------------------------------------
# Product Master
# ---------------------------------------------------------------------
products = [
    # product_id, product_name, brand, category, sub_category, pack_size_ml, unit_price
    ("BEV-001", "Spark Lemon Sparkling Water 500ml", "Spark", "Water", "Sparkling Water", 500, 45.0),
    ("BEV-002", "Spark Orange Sparkling Water 500ml", "Spark", "Water", "Sparkling Water", 500, 45.0),
    ("BEV-003", "PureSprings Still Water 1000ml", "PureSprings", "Water", "Still Water", 1000, 30.0),
    ("BEV-004", "PureSprings Still Water 500ml", "PureSprings", "Water", "Still Water", 500, 20.0),
    ("BEV-005", "CitrusBlast Orange Juice 1000ml", "CitrusBlast", "Juice", "Fruit Juice", 1000, 110.0),
    ("BEV-006", "CitrusBlast Apple Juice 1000ml", "CitrusBlast", "Juice", "Fruit Juice", 1000, 115.0),
    ("BEV-007", "Tropicana Mixed Fruit 250ml", "Tropicana", "Juice", "Fruit Juice", 250, 40.0),
    ("BEV-008", "VoltMax Energy Drink 250ml", "VoltMax", "Energy", "Energy Drink", 250, 95.0),
    ("BEV-009", "VoltMax Sugar-Free Energy 250ml", "VoltMax", "Energy", "Energy Drink", 250, 99.0),
    ("BEV-010", "PowerSprint Sports Drink 500ml", "PowerSprint", "Energy", "Sports Drink", 500, 60.0),
    ("BEV-011", "DairyFresh Milk Shake Chocolate 200ml", "DairyFresh", "Dairy", "Milk Shake", 200, 35.0),
    ("BEV-012", "DairyFresh Milk Shake Vanilla 200ml", "DairyFresh", "Dairy", "Milk Shake", 200, 35.0),
    ("BEV-013", "ColaCo Classic Cola 500ml", "ColaCo", "Carbonated", "Cola", 500, 50.0),
    ("BEV-014", "ColaCo Diet Cola 500ml", "ColaCo", "Carbonated", "Cola", 500, 50.0),
    ("BEV-015", "FizzUp Lemon-Lime Soda 750ml", "FizzUp", "Carbonated", "Flavoured Soda", 750, 65.0),
]
product_master = pd.DataFrame(
    products,
    columns=["product_id", "product_name", "brand", "category", "sub_category", "pack_size_ml", "unit_price"],
)

# ---------------------------------------------------------------------
# Store Master
# ---------------------------------------------------------------------
regions = ["North", "South", "East", "West"]
cities = {
    "North": ["Delhi", "Chandigarh", "Lucknow", "Jaipur", "Dehradun", "Amritsar", "Kanpur"],
    "South": ["Hyderabad", "Bengaluru", "Chennai", "Kochi", "Coimbatore", "Vijayawada", "Mysuru"],
    "East": ["Kolkata", "Bhubaneswar", "Patna", "Guwahati", "Ranchi", "Siliguri", "Cuttack"],
    "West": ["Mumbai", "Pune", "Ahmedabad", "Surat", "Nagpur", "Indore", "Vadodara"],
}
store_formats = ["Supermarket", "Hypermarket", "Convenience", "Wholesale"]
format_weights = [0.4, 0.2, 0.3, 0.1]

store_rows = []
store_counter = 1
for region in regions:
    n_stores = random.randint(7, 8)
    for i in range(n_stores):
        store_id = f"STR-{store_counter:03d}"
        city = random.choice(cities[region])
        fmt = np.random.choice(store_formats, p=format_weights)
        store_name_options = {
            "Supermarket": f"FreshMart {city}",
            "Hypermarket": f"MegaBazaar {city}",
            "Convenience": f"QuickStop {city}",
            "Wholesale": f"BulkBasket {city}",
        }
        store_rows.append((store_id, store_name_options[fmt] + f" #{i+1}", region, city, fmt))
        store_counter += 1

store_master = pd.DataFrame(store_rows, columns=["store_id", "store_name", "region", "city", "store_format"])

# ---------------------------------------------------------------------
# Sales & Promotions + Inventory
# ---------------------------------------------------------------------
promo_types = ["Price Cut", "BOGO", "Display Feature", "Bundle"]
promo_discount_ranges = {
    "Price Cut": (0.10, 0.30),
    "BOGO": (0.45, 0.55),   # effectively ~50% off (buy one get one)
    "Display Feature": (0.0, 0.10),
    "Bundle": (0.15, 0.25),
}
promo_uplift_ranges = {
    "Price Cut": (1.3, 1.8),
    "BOGO": (1.8, 2.6),
    "Display Feature": (1.2, 1.5),
    "Bundle": (1.4, 2.0),
}

week_starts = [START_DATE + timedelta(weeks=i) for i in range(N_WEEKS)]

sales_rows = []
inventory_rows = []

# Each (product, store) pair gets its own baseline demand + a few promo windows
for _, prod in product_master.iterrows():
    base_demand_by_store = {}
    for _, store in store_master.iterrows():
        # base weekly demand depends loosely on store format and category
        fmt_multiplier = {"Hypermarket": 1.6, "Supermarket": 1.2, "Convenience": 0.6, "Wholesale": 2.2}[store["store_format"]]
        cat_multiplier = {"Water": 1.3, "Carbonated": 1.4, "Juice": 0.9, "Energy": 0.7, "Dairy": 0.8}[prod["category"]]
        base = max(5, int(np.random.normal(20 * fmt_multiplier * cat_multiplier, 4)))
        base_demand_by_store[store["store_id"]] = base

    # Schedule 2-4 promo windows (1-2 weeks each) randomly across the year for this product
    n_promo_windows = random.randint(2, 4)
    promo_weeks_global = set()
    for _ in range(n_promo_windows):
        start_w = random.randint(0, N_WEEKS - 1)
        length = random.randint(1, 2)
        for w in range(start_w, min(start_w + length, N_WEEKS)):
            promo_weeks_global.add(w)

    for _, store in store_master.iterrows():
        store_id = store["store_id"]
        opening_stock = int(base_demand_by_store[store_id] * random.uniform(1.0, 1.5))  # thinner starting buffer

        # Not every store runs every promo window for this product (some regional variation)
        store_promo_weeks = {w for w in promo_weeks_global if random.random() < 0.7}

        for w_idx, week_start in enumerate(week_starts):
            base = base_demand_by_store[store_id]
            noise = np.random.normal(1.0, 0.12)
            is_promo = w_idx in store_promo_weeks

            if is_promo:
                promo_type = random.choice(promo_types)
                discount_pct = round(random.uniform(*promo_discount_ranges[promo_type]), 2)
                uplift = random.uniform(*promo_uplift_ranges[promo_type])
                units_sold = max(0, int(base * uplift * noise))
            else:
                promo_type = None
                discount_pct = 0.0
                units_sold = max(0, int(base * noise))

            unit_price = prod["unit_price"]
            revenue = round(units_sold * unit_price * (1 - discount_pct), 2)

            sales_rows.append({
                "week_start_date": week_start.isoformat(),
                "product_id": prod["product_id"],
                "store_id": store_id,
                "region": store["region"],
                "units_sold": units_sold,
                "revenue": revenue,
                "promotion_flag": is_promo,
                "promotion_type": promo_type,
                "discount_pct": discount_pct,
            })

            # --- Inventory ---
            # Restock target: try to keep ~3 weeks of average demand on hand,
            # with extra restock ahead of/at known promo weeks.
            avg_demand = base
            target_cover = avg_demand * (4 if (w_idx + 1 < N_WEEKS and (w_idx + 1) in store_promo_weeks) else 3)
            needed = max(0, target_cover - (opening_stock - units_sold))
            # ~20% of weeks have a delivery shortfall (supplier delay / under-allocation),
            # which combined with promo-driven demand spikes produces realistic stockouts
            if random.random() < 0.20:
                restock_factor = random.uniform(0.0, 0.4)
            else:
                restock_factor = random.uniform(0.85, 1.1)
            units_received = max(0, int(needed * restock_factor))

            closing_stock = opening_stock + units_received - units_sold
            stockout_flag = closing_stock <= 0
            closing_stock = max(0, closing_stock)

            inventory_rows.append({
                "week_start_date": week_start.isoformat(),
                "product_id": prod["product_id"],
                "store_id": store_id,
                "opening_stock": opening_stock,
                "units_received": units_received,
                "units_sold": units_sold,
                "closing_stock": closing_stock,
                "stockout_flag": stockout_flag,
            })

            opening_stock = closing_stock

sales_promotions = pd.DataFrame(sales_rows)
inventory = pd.DataFrame(inventory_rows)

# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------
import os
os.makedirs("data", exist_ok=True)
product_master.to_csv("data/product_master.csv", index=False)
store_master.to_csv("data/store_master.csv", index=False)
sales_promotions.to_csv("data/sales_promotions.csv", index=False)
inventory.to_csv("data/inventory.csv", index=False)

print("product_master:", product_master.shape)
print("store_master:", store_master.shape)
print("sales_promotions:", sales_promotions.shape)
print("inventory:", inventory.shape)
print("\nPromo weeks present:", sales_promotions['promotion_flag'].sum(), "of", len(sales_promotions))
print("\nSample sales rows:")
print(sales_promotions.head(3))
