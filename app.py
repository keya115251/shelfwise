"""
app.py - ShelfWise: FMCG Beverages Conversational Analytics Assistant

A Streamlit chat app that lets business users ask natural-language
questions about sales, promotions, inventory, regional performance, and
forecasts for a synthetic Beverages dataset.

Architecture:
  1. query_engine.parse_query() (rule-based) extracts intent + entities
     from the user's text via keyword/fuzzy matching, and assigns a
     confidence level (high/medium/low).
  2. If confidence is "low" AND an LLM API key is configured,
     llm_intent.classify_intent_with_llm() is used as a fallback to
     re-classify the intent. If no key is set, or classification fails,
     the rule-based intent is kept as-is - the app remains fully
     functional without any API key.
  3. query_engine.run_parsed_query() executes the (possibly overridden)
     intent against pandas, computing the actual numbers. This is the
     "source of truth" - deterministic, auditable, no hallucination
     risk on figures.
  4. llm_layer.rephrase_with_llm() (optional) takes that factual summary
     and asks a free LLM (Groq) to phrase it conversationally. Numbers
     are never recalculated by the LLM.
"""

import streamlit as st
import pandas as pd
from query_engine import FMCGDataStore, parse_query, run_parsed_query
from llm_layer import rephrase_with_llm, get_api_key
from llm_intent import classify_intent_with_llm

st.set_page_config(page_title="ShelfWise — Beverages AI Assistant", page_icon="🥤", layout="wide")


@st.cache_resource
def load_store():
    return FMCGDataStore(data_dir="data")


store = load_store()

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.title("🥤 ShelfWise")
    st.caption("Conversational analytics over synthetic FMCG sales, promo & inventory data")

    st.markdown("### Dataset coverage")
    st.write(f"**Date range:** {store.min_week.date()} → {store.max_week.date()}")
    st.write(f"**Products:** {len(store.products)}")
    st.write(f"**Stores:** {len(store.stores)}")
    st.write(f"**Regions:** {', '.join(store.regions)}")
    st.write(f"**Categories:** {', '.join(store.categories)}")

    st.markdown("---")
    if get_api_key():
        st.success("LLM features: enabled (Groq) — conversational phrasing + "
                    "fallback intent classification for ambiguous questions")
    else:
        st.info("LLM features: off — answers computed by rule-based engine only. "
                "Add GROQ_API_KEY in secrets to enable conversational phrasing and "
                "fallback intent classification.")

    st.markdown("---")
    st.markdown("### Example questions")
    examples = [
        "How did Spark Lemon Sparkling Water perform during BOGO promotions?",
        "Compare sales across regions for the Carbonated category",
        "What are the top performing products in the South region?",
        "Show me stockouts for juice products in the South region",
        "What's the inventory situation for ColaCo Classic Cola?",
        "Which products are overstocked?",
        "Show me sales for the last 8 weeks",
        "Forecast demand for ColaCo Classic Cola for the next 4 weeks",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["pending_query"] = ex

    st.markdown("---")
    if st.button("Clear conversation"):
        st.session_state["messages"] = []
        st.rerun()

# ---------------------------------------------------------------------
# Chat state
# ---------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": (
            "Hi! I'm your Beverages analytics assistant. Ask me about sales, "
            "promotions, regional performance, or inventory — for example, "
            "*\"How did Spark Lemon do during the BOGO promo in the North region?\"*"
        )}
    ]

# Render history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("table") is not None:
            st.dataframe(msg["table"], use_container_width=True)

# ---------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------
pending = st.session_state.pop("pending_query", None)
user_input = st.chat_input("Ask about sales, promotions, regions, or inventory...")

query_text = pending or user_input

if query_text:
    st.session_state["messages"].append({"role": "user", "content": query_text})
    with st.chat_message("user"):
        st.markdown(query_text)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing data..."):
            parsed = parse_query(query_text, store)
            parsed["entities"]["raw_text"] = query_text

            intent_source = "rule-based"
            if parsed["confidence"] == "low":
                llm_intent, used_classifier = classify_intent_with_llm(query_text)
                if used_classifier and llm_intent:
                    parsed["intent"] = llm_intent
                    intent_source = "LLM fallback (Groq)"

            result = run_parsed_query(parsed, store)
            factual_summary = result["summary"]
            final_text, used_llm = rephrase_with_llm(query_text, factual_summary)

        st.markdown(final_text)

        table = result.get("table")
        if table is not None and not table.empty:
            st.dataframe(table, use_container_width=True)

        with st.expander("Show underlying data summary (rule-based, exact figures)"):
            st.code(factual_summary)
            st.caption(
                f"Detected intent: `{result['intent']}` (source: {intent_source}, "
                f"rule-based confidence: {parsed['confidence']}) | LLM phrasing used: {used_llm}"
            )

    st.session_state["messages"].append({
        "role": "assistant",
        "content": final_text,
        "table": table if table is not None and not table.empty else None,
    })

st.markdown("---")
st.caption(
    "⚠️ This assistant computes figures directly from the synthetic dataset using a "
    "deterministic query engine. Optional LLM phrasing (Groq) only rewords the answer "
    "and does not alter any numbers. Built for an AI Engineering assessment — "
    "all data is synthetically generated and does not represent real sales."
)
