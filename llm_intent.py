"""
llm_intent.py

Optional LLM-based intent classification fallback.

The rule-based parser in query_engine.py handles the large majority of
expected questions via keyword/entity matching and assigns a confidence
level ("high", "medium", "low"). This module is ONLY invoked when that
confidence is "low" - i.e. the rule-based parser couldn't confidently
match a known intent.

Cost-control design:
  - This is a SECOND, separate optional API call (on top of the
    phrasing call in llm_layer.py) - but it only fires for queries the
    rule-based engine doesn't already handle well, which should be a
    small minority of traffic for the documented example questions.
  - If no API key is configured, this module is a no-op: the original
    rule-based intent ("sales_summary" by default) is kept as-is.
  - On any API error, falls back to the original rule-based intent
    rather than failing the whole request.
"""

import json
import requests
from llm_layer import get_api_key, GROQ_API_URL, GROQ_MODEL
from query_engine import VALID_INTENTS

CLASSIFIER_SYSTEM_PROMPT = (
    "You are an intent classifier for an FMCG Beverages analytics assistant. "
    "Given a user's question, classify it into EXACTLY ONE of these intents:\n\n"
    "- sales_summary: general sales/units/revenue performance for a product, "
    "region, category, or overall\n"
    "- promo_performance: questions about promotions, campaigns, discounts, "
    "BOGO, or promo uplift\n"
    "- regional_comparison: comparing sales/performance across regions\n"
    "- product_ranking: top/best/worst/lowest performing products\n"
    "- stockouts: questions about stockouts or items being out of stock\n"
    "- overstock: questions about excess/overstocked inventory\n"
    "- inventory_summary: general inventory/stock level questions\n"
    "- forecast: questions asking to predict/project future sales or demand\n\n"
    "Respond with ONLY a JSON object: {\"intent\": \"<one of the above>\"}. "
    "No other text."
)


def classify_intent_with_llm(user_question):
    """Returns (intent: str|None, used_llm: bool).
    Returns (None, False) if no API key or on any failure - caller should
    keep the rule-based intent in that case."""
    api_key = get_api_key()
    if not api_key:
        return None, False

    try:
        resp = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_question},
                ],
                "temperature": 0,
                "max_tokens": 50,
                "response_format": {"type": "json_object"},
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        parsed = json.loads(content)
        intent = parsed.get("intent")
        if intent in VALID_INTENTS:
            return intent, True
        return None, False
    except Exception:
        return None, False
