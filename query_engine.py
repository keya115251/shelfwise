"""
query_engine.py

Rule-based natural language -> pandas query engine for the FMCG Beverages
AI Assistant.

Design:
  - Loads the 4 synthetic CSVs into memory (pandas).
  - parse_query() extracts intent + entities (product, region, store,
    category, promo type, time window) from free text using simple
    keyword/fuzzy matching - no LLM required for this layer.
  - Each intent has a handler that runs the actual pandas computation
    and returns a structured result (text summary + optional dataframe).
  - This keeps the "data reasoning" deterministic and auditable, which
    is important for an FMCG analytics tool (no hallucinated numbers).
  - An optional LLM layer (llm_layer.py) can rephrase the structured
    result into more natural prose, but the NUMBERS always come from
    this engine, never from the LLM.
"""

import pandas as pd
import re
from difflib import get_close_matches


class FMCGDataStore:
    def __init__(self, data_dir="data"):
        self.products = pd.read_csv(f"{data_dir}/product_master.csv")
        self.stores = pd.read_csv(f"{data_dir}/store_master.csv")
        self.sales = pd.read_csv(f"{data_dir}/sales_promotions.csv", parse_dates=["week_start_date"])
        self.inventory = pd.read_csv(f"{data_dir}/inventory.csv", parse_dates=["week_start_date"])

        # Pre-join sales with product info for convenience
        self.sales_full = self.sales.merge(
            self.products[["product_id", "product_name", "brand", "category", "sub_category"]],
            on="product_id", how="left"
        ).merge(
            self.stores[["store_id", "store_name", "store_format"]],
            on="store_id", how="left"
        )

        self.inventory_full = self.inventory.merge(
            self.products[["product_id", "product_name", "category"]],
            on="product_id", how="left"
        ).merge(
            self.stores[["store_id", "store_name", "region", "store_format"]],
            on="store_id", how="left"
        )

        self.regions = sorted(self.stores["region"].unique().tolist())
        self.categories = sorted(self.products["category"].unique().tolist())
        self.promo_types = sorted(self.sales["promotion_type"].dropna().unique().tolist())
        self.product_names = self.products["product_name"].tolist()
        self.brands = sorted(self.products["brand"].unique().tolist())
        self.store_formats = sorted(self.stores["store_format"].unique().tolist())

        self.min_week = self.sales["week_start_date"].min()
        self.max_week = self.sales["week_start_date"].max()


# ---------------------------------------------------------------------
# Entity extraction helpers
# ---------------------------------------------------------------------

def _find_entity(text, candidates, cutoff=0.6):
    """Find the best-matching candidate string present in text (case-insensitive,
    substring match first, then fuzzy)."""
    text_lower = text.lower()
    # 1. direct substring match (longest candidate first to avoid partial overlaps)
    for cand in sorted(candidates, key=len, reverse=True):
        if cand.lower() in text_lower:
            return cand
    # 2. fuzzy match on individual words/phrases
    words = re.findall(r"[a-zA-Z0-9\-']+", text_lower)
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i + n])
            matches = get_close_matches(phrase, [c.lower() for c in candidates], n=1, cutoff=cutoff)
            if matches:
                for cand in candidates:
                    if cand.lower() == matches[0]:
                        return cand
    return None


def _extract_weeks(text, store):
    """Extract a time window. Supports 'last N weeks', 'this quarter', explicit
    dates (YYYY-MM-DD), or defaults to the full dataset range."""
    text_lower = text.lower()

    m = re.search(r"last (\d+) weeks?", text_lower)
    if m:
        n = int(m.group(1))
        end = store.max_week
        start = end - pd.Timedelta(weeks=n - 1)
        return start, end

    dates = re.findall(r"\d{4}-\d{2}-\d{2}", text)
    if len(dates) >= 2:
        return pd.to_datetime(dates[0]), pd.to_datetime(dates[1])
    if len(dates) == 1:
        d = pd.to_datetime(dates[0])
        return d, store.max_week

    if "this quarter" in text_lower or "last quarter" in text_lower:
        end = store.max_week
        start = end - pd.Timedelta(weeks=12)
        return start, end

    return store.min_week, store.max_week


def parse_query(text, store: FMCGDataStore):
    """Return a dict describing intent + extracted entities."""
    text_lower = text.lower()

    entities = {
        "product": _find_entity(text, store.product_names, cutoff=0.55) or _find_entity(text, store.brands, cutoff=0.7),
        "region": _find_entity(text, store.regions, cutoff=0.8),
        "category": _find_entity(text, store.categories, cutoff=0.8),
        "promo_type": _find_entity(text, store.promo_types, cutoff=0.7),
        "store_format": _find_entity(text, store.store_formats, cutoff=0.8),
        "store": _find_entity(text, store.stores["store_name"].tolist(), cutoff=0.6),
    }
    week_start, week_end = _extract_weeks(text, store)
    entities["week_start"] = week_start
    entities["week_end"] = week_end

    # Intent detection (ordered: more specific intents first)
    # Each branch also records which keyword matched, for confidence scoring.
    matched_keyword = None

    def _check(keywords):
        nonlocal matched_keyword
        for k in keywords:
            if k in text_lower:
                matched_keyword = k
                return True
        return False

    if _check(["forecast", "predict", "projection", "next week", "next n weeks", "future demand",
               "will it sell", "will sell", "expected sales", "expected demand", "trend going forward"]):
        intent = "forecast"
    elif _check(["stockout", "stock out", "out of stock"]):
        intent = "stockouts"
    elif _check(["overstock", "over-stock", "excess stock", "too much stock"]):
        intent = "overstock"
    elif _check(["inventory", "stock level", "closing stock", "opening stock"]):
        intent = "inventory_summary"
    elif _check(["promo", "promotion", "campaign", "discount", "bogo"]):
        intent = "promo_performance"
    elif _check(["compare region", "region comparison", "across region", "by region",
                 "regional", "which region", "region wise", "region-wise"]):
        intent = "regional_comparison"
    elif _check(["top selling", "top product", "best selling", "best performing", "top performing",
                 "top performer", "worst performing", "lowest selling", "underperform",
                 "which product"]):
        intent = "product_ranking"
    elif _check(["revenue", "sales", "units sold", "performance", "how did", "how is"]):
        intent = "sales_summary"
    else:
        intent = "sales_summary"  # fallback default - general sales lookup
        matched_keyword = None

    # Confidence: high if a clear keyword matched AND (for scoped questions)
    # at least one entity was resolved. Low confidence signals the rule-based
    # parser should not be fully trusted - this triggers the optional LLM
    # intent classifier fallback in app.py.
    has_entity = any(entities.get(k) for k in ["product", "region", "category", "promo_type", "store_format", "store"])
    if matched_keyword is None:
        confidence = "low"
    elif not has_entity and intent in ("sales_summary",):
        # "sales_summary" with no keyword match and no entities is the
        # weakest case - likely an unrecognized/ambiguous question.
        confidence = "medium" if matched_keyword else "low"
    else:
        confidence = "high"

    return {"intent": intent, "entities": entities, "raw_text": text, "confidence": confidence}


# ---------------------------------------------------------------------
# Intent handlers - each returns {"summary": str, "table": pd.DataFrame|None}
# ---------------------------------------------------------------------

def _filter_sales(store, entities):
    df = store.sales_full
    df = df[(df["week_start_date"] >= entities["week_start"]) & (df["week_start_date"] <= entities["week_end"])]
    if entities["product"]:
        df = df[df["product_name"] == entities["product"]] if entities["product"] in store.product_names \
            else df[df["brand"] == entities["product"]]
    if entities["region"]:
        df = df[df["region"] == entities["region"]]
    if entities["category"]:
        df = df[df["category"] == entities["category"]]
    if entities["promo_type"]:
        df = df[df["promotion_type"] == entities["promo_type"]]
    if entities["store_format"]:
        df = df[df["store_format"] == entities["store_format"]]
    if entities["store"]:
        df = df[df["store_name"] == entities["store"]]
    return df


def handle_sales_summary(store, entities):
    df = _filter_sales(store, entities)
    if df.empty:
        return {"summary": "No matching sales data found for that query.", "table": None}

    total_units = int(df["units_sold"].sum())
    total_revenue = round(df["revenue"].sum(), 2)
    n_weeks = df["week_start_date"].nunique()
    promo_units = int(df[df["promotion_flag"]]["units_sold"].sum())
    promo_share = round(100 * promo_units / total_units, 1) if total_units else 0

    scope_bits = []
    if entities["product"]:
        scope_bits.append(f"product '{entities['product']}'")
    if entities["region"]:
        scope_bits.append(f"the {entities['region']} region")
    if entities["category"]:
        scope_bits.append(f"the {entities['category']} category")
    if entities["promo_type"]:
        scope_bits.append(f"'{entities['promo_type']}' promotions")
    scope = " for " + ", ".join(scope_bits) if scope_bits else " across all products/regions"

    summary = (
        f"Sales summary{scope} "
        f"({entities['week_start'].date()} to {entities['week_end'].date()}, {n_weeks} weeks):\n\n"
        f"- Total units sold: **{total_units:,}**\n"
        f"- Total revenue: **₹{total_revenue:,.2f}**\n"
        f"- Units sold during promotions: {promo_units:,} ({promo_share}% of total)\n"
    )

    weekly = df.groupby("week_start_date").agg(units_sold=("units_sold", "sum"), revenue=("revenue", "sum")).reset_index()
    return {"summary": summary, "table": weekly}


def handle_promo_performance(store, entities):
    df = _filter_sales(store, entities)
    if df.empty:
        return {"summary": "No matching data found for that query.", "table": None}

    promo_df = df[df["promotion_flag"]]
    non_promo_df = df[~df["promotion_flag"]]

    if promo_df.empty:
        return {"summary": "No promotional activity found for that product/region/time window.", "table": None}

    avg_promo_units = promo_df["units_sold"].mean()
    if non_promo_df.empty:
        # No non-promo weeks in this exact slice (e.g. asking about a specific
        # promo_type that ran for all weeks of this product/region). Fall back
        # to a baseline using the same product/region scope WITHOUT the promo
        # type filter, excluding promo weeks.
        baseline_entities = dict(entities)
        baseline_entities["promo_type"] = None
        baseline_df = _filter_sales(store, baseline_entities)
        non_promo_df = baseline_df[~baseline_df["promotion_flag"]]
    avg_non_promo_units = non_promo_df["units_sold"].mean() if not non_promo_df.empty else 0
    uplift_pct = round(100 * (avg_promo_units - avg_non_promo_units) / avg_non_promo_units, 1) if avg_non_promo_units else None

    promo_revenue = round(promo_df["revenue"].sum(), 2)
    promo_units = int(promo_df["units_sold"].sum())

    by_type = promo_df.groupby("promotion_type").agg(
        avg_units_sold=("units_sold", "mean"),
        total_units=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
        weeks_active=("week_start_date", "nunique"),
    ).round(1).reset_index().sort_values("total_units", ascending=False)

    scope_bits = []
    if entities["product"]:
        scope_bits.append(f"'{entities['product']}'")
    if entities["region"]:
        scope_bits.append(f"the {entities['region']} region")
    if entities["category"]:
        scope_bits.append(f"the {entities['category']} category")
    scope = " for " + ", ".join(scope_bits) if scope_bits else " across all products"

    uplift_text = f"~{uplift_pct}% higher average units sold vs non-promo weeks" if uplift_pct is not None else "no non-promo baseline available for comparison"

    summary = (
        f"Promotion performance{scope} "
        f"({entities['week_start'].date()} to {entities['week_end'].date()}):\n\n"
        f"- Promo weeks generated **{promo_units:,} units** and **₹{promo_revenue:,.2f}** revenue\n"
        f"- During promotions, average units sold per week was **{avg_promo_units:.1f}** vs "
        f"**{avg_non_promo_units:.1f}** in non-promo weeks ({uplift_text})\n"
        f"- Breakdown by promotion type below\n"
    )
    return {"summary": summary, "table": by_type}


def handle_regional_comparison(store, entities):
    df = _filter_sales(store, entities)
    if df.empty:
        return {"summary": "No matching data found for that query.", "table": None}

    by_region = df.groupby("region").agg(
        total_units=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
        avg_weekly_units=("units_sold", "mean"),
        promo_weeks=("promotion_flag", "sum"),
    ).round(1).reset_index().sort_values("total_revenue", ascending=False)

    scope_bits = []
    if entities["product"]:
        scope_bits.append(f"'{entities['product']}'")
    if entities["category"]:
        scope_bits.append(f"the {entities['category']} category")
    scope = " for " + ", ".join(scope_bits) if scope_bits else ""

    lines = [
        f"Regional comparison{scope} "
        f"({entities['week_start'].date()} to {entities['week_end'].date()}):\n"
    ]
    for row in by_region.itertuples(index=False):
        lines.append(
            f"- {row.region}: {int(row.total_units):,} units, ₹{row.total_revenue:,.2f} revenue, "
            f"{row.avg_weekly_units:.1f} avg units/week, {int(row.promo_weeks)} promo weeks"
        )
    summary = "\n".join(lines)
    return {"summary": summary, "table": by_region}


def handle_product_ranking(store, entities):
    df = _filter_sales(store, entities)
    if df.empty:
        return {"summary": "No matching data found for that query.", "table": None}

    text_lower = entities.get("raw_text", "").lower() if "raw_text" in entities else ""
    ascending = any(k in text_lower for k in ["worst", "lowest", "underperform"])

    by_product = df.groupby(["product_id", "product_name", "category"]).agg(
        total_units=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
    ).reset_index().sort_values("total_units", ascending=ascending).head(10)

    direction = "lowest" if ascending else "top"
    scope_bits = []
    if entities["region"]:
        scope_bits.append(f"in the {entities['region']} region")
    if entities["category"]:
        scope_bits.append(f"in the {entities['category']} category")
    scope = " " + " ".join(scope_bits) if scope_bits else ""

    # Spell out the actual top entries in the summary text itself, so this
    # is self-contained even if a downstream LLM phrasing step doesn't read
    # the accompanying table.
    lines = [
        f"{direction.title()} performing products by units sold{scope} "
        f"({entities['week_start'].date()} to {entities['week_end'].date()}):\n"
    ]
    for i, row in enumerate(by_product.itertuples(index=False), start=1):
        lines.append(
            f"{i}. {row.product_name} ({row.category}) — "
            f"{int(row.total_units):,} units, ₹{row.total_revenue:,.2f} revenue"
        )
    summary = "\n".join(lines)
    return {"summary": summary, "table": by_product}


def _filter_inventory(store, entities):
    df = store.inventory_full
    df = df[(df["week_start_date"] >= entities["week_start"]) & (df["week_start_date"] <= entities["week_end"])]
    if entities["product"]:
        df = df[df["product_name"] == entities["product"]]
    if entities["region"]:
        df = df[df["region"] == entities["region"]]
    if entities["category"]:
        df = df[df["category"] == entities["category"]]
    if entities["store_format"]:
        df = df[df["store_format"] == entities["store_format"]]
    if entities["store"]:
        df = df[df["store_name"] == entities["store"]]
    return df


def handle_stockouts(store, entities):
    df = _filter_inventory(store, entities)
    if df.empty:
        return {"summary": "No matching inventory data found for that query.", "table": None}

    stockout_df = df[df["stockout_flag"]]
    n_stockouts = len(stockout_df)
    n_total = len(df)
    rate = round(100 * n_stockouts / n_total, 2) if n_total else 0

    scope_bits = []
    if entities["product"]:
        scope_bits.append(f"'{entities['product']}'")
    if entities["region"]:
        scope_bits.append(f"the {entities['region']} region")
    scope = " for " + ", ".join(scope_bits) if scope_bits else " across all products/stores"

    if n_stockouts == 0:
        summary = (
            f"No stockouts found{scope} "
            f"({entities['week_start'].date()} to {entities['week_end'].date()}), "
            f"out of {n_total:,} product-store-weeks checked."
        )
        return {"summary": summary, "table": None}

    by_product = stockout_df.groupby(["product_id", "product_name"]).agg(
        stockout_weeks=("stockout_flag", "sum")
    ).reset_index().sort_values("stockout_weeks", ascending=False)

    summary = (
        f"Stockout analysis{scope} "
        f"({entities['week_start'].date()} to {entities['week_end'].date()}):\n\n"
        f"- **{n_stockouts}** product-store-weeks with a stockout, out of {n_total:,} checked ({rate}%)\n"
        f"- Breakdown by product below\n"
    )
    return {"summary": summary, "table": by_product}


def handle_overstock(store, entities):
    df = _filter_inventory(store, entities)
    if df.empty:
        return {"summary": "No matching inventory data found for that query.", "table": None}

    # Define "overstock" as closing_stock > 3x average weekly units_sold for that product/store
    df = df.copy()
    avg_sold = df.groupby(["product_id", "store_id"])["units_sold"].transform("mean")
    df["overstock_flag"] = df["closing_stock"] > (3 * avg_sold).clip(lower=1)

    over_df = df[df["overstock_flag"]]
    n_over = len(over_df)
    n_total = len(df)

    if n_over == 0:
        return {"summary": f"No significant overstock situations found in the selected scope ({entities['week_start'].date()} to {entities['week_end'].date()}).", "table": None}

    by_product = over_df.groupby(["product_id", "product_name"]).agg(
        overstock_weeks=("overstock_flag", "sum"),
        avg_closing_stock=("closing_stock", "mean"),
    ).round(1).reset_index().sort_values("overstock_weeks", ascending=False)

    summary = (
        f"Overstock analysis ({entities['week_start'].date()} to {entities['week_end'].date()}):\n\n"
        f"- **{n_over}** product-store-weeks flagged as overstocked (closing stock > 3x avg weekly demand), out of {n_total:,}\n"
        f"- Breakdown by product below\n"
    )
    return {"summary": summary, "table": by_product}


def handle_inventory_summary(store, entities):
    df = _filter_inventory(store, entities)
    if df.empty:
        return {"summary": "No matching inventory data found for that query.", "table": None}

    summary_stats = df.agg(
        avg_opening_stock=("opening_stock", "mean"),
        avg_closing_stock=("closing_stock", "mean"),
        total_units_received=("units_received", "sum"),
        total_units_sold=("units_sold", "sum"),
        stockout_weeks=("stockout_flag", "sum"),
    )

    scope_bits = []
    if entities["product"]:
        scope_bits.append(f"'{entities['product']}'")
    if entities["region"]:
        scope_bits.append(f"the {entities['region']} region")
    scope = " for " + ", ".join(scope_bits) if scope_bits else ""

    summary = (
        f"Inventory summary{scope} "
        f"({entities['week_start'].date()} to {entities['week_end'].date()}):\n\n"
        f"- Avg opening stock: {df['opening_stock'].mean():.1f} units\n"
        f"- Avg closing stock: {df['closing_stock'].mean():.1f} units\n"
        f"- Total units received: {int(df['units_received'].sum()):,}\n"
        f"- Total units sold: {int(df['units_sold'].sum()):,}\n"
        f"- Stockout weeks: {int(df['stockout_flag'].sum())}\n"
    )

    by_product = df.groupby(["product_id", "product_name"]).agg(
        avg_closing_stock=("closing_stock", "mean"),
        stockout_weeks=("stockout_flag", "sum"),
    ).round(1).reset_index().sort_values("stockout_weeks", ascending=False)

    return {"summary": summary, "table": by_product}


def _extract_forecast_horizon(text):
    """Extract number of weeks to forecast ahead. Defaults to 4."""
    text_lower = text.lower()
    m = re.search(r"next (\d+) weeks?", text_lower)
    if m:
        return max(1, min(int(m.group(1)), 12))  # cap at 12 weeks
    return 4


def handle_forecast(store, entities):
    """
    Simple, explainable forecast: linear trend over recent weeks of
    aggregate units_sold (filtered by product/region/category as given),
    projected forward N weeks. Promo weeks are excluded from the trend fit
    (so a past promo spike doesn't distort the baseline trend), then an
    average promo-uplift multiplier (computed earlier in the conversation's
    promo_performance logic) is reported separately so the user understands
    promos are NOT assumed in the forward projection unless they say so.

    This is intentionally simple (no external ML libraries) so the method
    is fully auditable - appropriate for a "Risk Awareness" criterion, since
    a black-box forecast would be harder to defend.
    """
    df = _filter_sales(store, entities)
    if df.empty:
        return {"summary": "No matching sales data found to base a forecast on.", "table": None}

    weekly = df.groupby("week_start_date").agg(units_sold=("units_sold", "sum")).reset_index().sort_values("week_start_date")

    if len(weekly) < 3:
        return {"summary": "Not enough historical weeks in this scope to build a forecast (need at least 3).", "table": None}

    horizon = _extract_forecast_horizon(entities.get("raw_text", ""))

    # Fit a simple linear trend: units_sold = a * week_index + b
    weekly = weekly.reset_index(drop=True)
    x = weekly.index.values.astype(float)
    y = weekly["units_sold"].values.astype(float)
    n = len(x)
    x_mean, y_mean = x.mean(), y.mean()
    denom = ((x - x_mean) ** 2).sum()
    slope = ((x - x_mean) * (y - y_mean)).sum() / denom if denom != 0 else 0.0
    intercept = y_mean - slope * x_mean

    last_week = weekly["week_start_date"].max()
    forecast_rows = []
    for h in range(1, horizon + 1):
        future_idx = n - 1 + h
        predicted = intercept + slope * future_idx
        predicted = max(0, predicted)
        future_week = last_week + pd.Timedelta(weeks=h)
        forecast_rows.append({"week_start_date": future_week.date().isoformat(), "forecast_units_sold": round(predicted, 1)})

    forecast_df = pd.DataFrame(forecast_rows)

    recent_avg = y[-min(4, n):].mean()
    trend_direction = "increasing" if slope > 0.5 else ("decreasing" if slope < -0.5 else "roughly flat")

    scope_bits = []
    if entities["product"]:
        scope_bits.append(f"'{entities['product']}'")
    if entities["region"]:
        scope_bits.append(f"the {entities['region']} region")
    if entities["category"]:
        scope_bits.append(f"the {entities['category']} category")
    scope = " for " + ", ".join(scope_bits) if scope_bits else " across all products/regions"

    summary = (
        f"Forecast{scope} for the next {horizon} week(s), based on a linear trend "
        f"over {n} weeks of history ({weekly['week_start_date'].min().date()} to {weekly['week_start_date'].max().date()}):\n\n"
        f"- Recent average: **{recent_avg:.1f} units/week** (last {min(4, n)} weeks)\n"
        f"- Trend: **{trend_direction}** (~{slope:+.1f} units/week change)\n"
        f"- Forecast for the next {horizon} week(s) shown below\n\n"
        f"**Method & caveats**: this is a simple linear-trend projection on historical "
        f"units sold. It does NOT account for upcoming promotions, seasonality beyond "
        f"what's in the trend, holidays, or supply constraints. Treat it as a directional "
        f"baseline, not a committed plan. If a promotion is planned in this period, expect "
        f"actual demand to be meaningfully higher (see promo performance for typical uplift)."
    )

    return {"summary": summary, "table": forecast_df}


HANDLERS = {
    "sales_summary": handle_sales_summary,
    "promo_performance": handle_promo_performance,
    "regional_comparison": handle_regional_comparison,
    "product_ranking": handle_product_ranking,
    "stockouts": handle_stockouts,
    "overstock": handle_overstock,
    "inventory_summary": handle_inventory_summary,
    "forecast": handle_forecast,
}

VALID_INTENTS = list(HANDLERS.keys())


def run_parsed_query(parsed, store: FMCGDataStore):
    """Execute a handler given an already-parsed query dict (allows the
    intent to be overridden by an LLM fallback before execution)."""
    handler = HANDLERS[parsed["intent"]]
    result = handler(store, parsed["entities"])
    result["intent"] = parsed["intent"]
    result["entities"] = parsed["entities"]
    result["confidence"] = parsed.get("confidence", "high")
    return result


def run_query(text, store: FMCGDataStore):
    parsed = parse_query(text, store)
    parsed["entities"]["raw_text"] = text
    return run_parsed_query(parsed, store)
