import os
import json
import streamlit as st
from google import genai
from google.genai import types

# Page setup
st.set_page_config(page_title="AI Chat Application (LLM API)", page_icon="💬", layout="centered")

st.title("💬 AI Chat Application (LLM API)")
st.caption("Built with Python, Streamlit & Google Gemini API — Codomax Module 03")

# Load API key securely from Streamlit Secrets or environment variable
api_key = None
if "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
else:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found. Add it in Streamlit Secrets or as an environment variable.")
    st.stop()

client = genai.Client(api_key=api_key)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0
if "prompt_tokens" not in st.session_state:
    st.session_state.prompt_tokens = 0
if "output_tokens" not in st.session_state:
    st.session_state.output_tokens = 0

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Model Settings")

    model_name = st.selectbox(
        "Model",
        ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"],
        index=0,
    )

    system_instruction = st.text_area(
        "Custom System Instructions",
        value="You are a helpful, clear, and concise AI assistant.",
        height=100,
    )

    temperature = st.slider(
        "Temperature (creativity)",
        min_value=0.0,
        max_value=2.0,
        value=0.70,
        step=0.05,
        format="%.2f",
    )

    max_output_tokens = st.slider(
        "Max Output Tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
    )

    json_mode = st.checkbox("Structured JSON Response Mode", value=False)

    st.divider()
    st.subheader("📊 Session Usage")
    st.write(f"**Prompt Tokens:** {st.session_state.prompt_tokens}")
    st.write(f"**Output Tokens:** {st.session_state.output_tokens}")
    st.write(f"**Total Tokens:** {st.session_state.total_tokens}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.total_tokens = 0
        st.session_state.prompt_tokens = 0
        st.session_state.output_tokens = 0
        st.rerun()

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("is_json"):
            try:
                st.json(json.loads(msg["content"]))
            except Exception:
                st.markdown(msg["content"])
        else:
            st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt, "is_json": False})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build multi-turn conversation history for Gemini API
    contents = []
    for m in st.session_state.messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))

    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }

    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "key_points": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["answer", "key_points"],
        }

    config = types.GenerateContentConfig(**config_kwargs)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )

            reply_text = response.text or ""

            # Track token usage
            usage = getattr(response, "usage_metadata", None)
            if usage:
                st.session_state.prompt_tokens += getattr(usage, "prompt_token_count", 0) or 0
                st.session_state.output_tokens += getattr(usage, "candidates_token_count", 0) or 0
                st.session_state.total_tokens += getattr(usage, "total_token_count", 0) or 0

            if json_mode:
                try:
                    parsed = json.loads(reply_text)
                    st.json(parsed)
                except json.JSONDecodeError:
                    st.markdown(reply_text)
            else:
                st.markdown(reply_text)

            st.session_state.messages.append(
                {"role": "assistant", "content": reply_text, "is_json": json_mode}
            )

        except Exception as e:
            st.error(f"API Error: {e}")
            st.info("Tip: Check your API key, rate limits, or try switching the model in the sidebar.")
