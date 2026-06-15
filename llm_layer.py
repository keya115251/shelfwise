"""
llm_layer.py

Optional LLM phrasing layer.

The rule-based query_engine.py produces the FACTUAL summary + numbers.
This module optionally takes that factual summary and asks a free LLM
(Groq's free-tier API) to rephrase it into a more conversational answer
for the business user, WITHOUT changing any numbers.

If no API key is configured (st.secrets / env var GROQ_API_KEY missing),
the app falls back to returning the rule-based summary as-is - the
assistant remains fully functional without any LLM.

Why Groq: generous free tier, fast inference, simple OpenAI-compatible
REST API - works fine from Streamlit Community Cloud without needing a
local Ollama instance.
"""

import os
import requests

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = (
    "You are an analytics assistant for a Consumer Goods (FMCG) Beverages team. "
    "You will be given a user's question and a FACTUAL data summary that was "
    "computed directly from the company's data (numbers are accurate and must "
    "not be changed, invented, or recalculated). "
    "Rewrite the factual summary as a clear, friendly, conversational answer "
    "for a business user. Keep ALL numbers, percentages, and figures EXACTLY "
    "as given. Do not add any numbers that were not in the factual summary. "
    "Keep it concise (3-6 sentences plus bullet points if useful). "
    "If the factual summary says no data was found, politely explain that "
    "and suggest the user rephrase or check the product/region name."
)


def get_api_key():
    # Try Streamlit secrets first, then environment variable
    try:
        import streamlit as st
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY")


def rephrase_with_llm(user_question, factual_summary):
    """Returns (text, used_llm: bool)."""
    api_key = get_api_key()
    if not api_key:
        return factual_summary, False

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
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"User question: {user_question}\n\nFactual data summary:\n{factual_summary}"},
                ],
                "temperature": 0.3,
                "max_tokens": 400,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return text, True
    except Exception as e:
        # Fail gracefully - fall back to the rule-based summary
        return factual_summary + f"\n\n_(LLM phrasing unavailable: {e})_", False
