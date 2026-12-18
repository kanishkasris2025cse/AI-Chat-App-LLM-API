import os
import json
import streamlit as st
from google import genai
from google.genai import types

# Page setup
st.set_page_config(page_title="AI Chat Application", page_icon="💬", layout="centered")
st.title("💬 AI Chat Application (LLM API)")
st.caption("Built with Python, Streamlit & Google Gemini API — Codomax Module 03")

# Load API key securely from Streamlit Secrets or Environment Variable
api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Missing API key! Please set GEMINI_API_KEY in Streamlit Secrets or as an environment variable.")
    st.stop()

client = genai.Client(api_key=api_key)

# Sidebar controls (custom instructions, parameters & cost awareness)
with st.sidebar:
    st.header("⚙️ Model Settings")
    model_name = st.selectbox(
        "Model",
        ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
        index=0,
    )
    system_instruction = st.text_area(
        "Custom System Instructions",
        value="You are a helpful, clear, and concise AI assistant.",
        height=90,
    )
    temperature = st.slider("Temperature (creativity)", 0.0, 1.5, 0.7, 0.1)
    max_output_tokens = st.slider("Max Output Tokens", 128, 2048, 512, 64)
    json_mode = st.checkbox("Structured JSON Response Mode", value=False)

    st.divider()
    st.subheader("📊 Session Usage")
    if "total_tokens" not in st.session_state:
        st.session_state.total_tokens = 0
    st.metric("Total Tokens Used", st.session_state.total_tokens)

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_tokens = 0
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("is_json"):
            st.code(msg["content"], language="json")
        else:
            st.markdown(msg["content"])

# Chat input
if user_prompt := st.chat_input("Ask me anything..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt, "is_json": False})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Build conversation history in Gemini format
                contents = []
                for m in st.session_state.messages:
                    role = "user" if m["role"] == "user" else "model"
                    contents.append(
                        types.Content(role=role, parts=[types.Part.from_text(text=m["content"])])
                    )

                active_system = system_instruction
                config_kwargs = {
                    "system_instruction": active_system,
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                }
                if json_mode:
                    config_kwargs["response_mime_type"] = "application/json"
                    config_kwargs["system_instruction"] = (
                        active_system
                        + " Respond ONLY with a valid JSON object containing keys: 'answer' and 'key_points' (list of strings)."
                    )

                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )

                reply = response.text or "No response generated."

                # Track token usage if returned by the API
                if getattr(response, "usage_metadata", None):
                    st.session_state.total_tokens += response.usage_metadata.total_token_count or 0

                if json_mode:
                    try:
                        reply = json.dumps(json.loads(reply), indent=2)
                    except json.JSONDecodeError:
                        pass
                    st.code(reply, language="json")
                else:
                    st.markdown(reply)

                st.session_state.messages.append({"role": "assistant", "content": reply, "is_json": json_mode})

            except Exception as e:
                st.error(f"API Error: {e}")
                st.info("Tip: Check your API key, rate limits, or try switching the model in the sidebar.")
