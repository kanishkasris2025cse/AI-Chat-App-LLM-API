# AI Chat Application — LLM APIs & Application Development

**Intern:** Kanishka Sri S  
**Module 03:** LLM APIs & Application Development (Codomax Digital Solutions)  
**Tech Stack:** Python, Streamlit, Google Gemini API (google-genai)

## Features Implemented
- **Secure API Authentication:** Reads GEMINI_API_KEY from Streamlit Secrets or environment variables (no hardcoded keys).
- **Multi-Turn Chat History:** Maintains full user / assistant conversation state across turns.
- **Custom System Instructions:** Editable persona and behavior instructions in the sidebar.
- **Model Parameter Controls:** Adjustable model, temperature, and max_output_tokens.
- **Structured JSON Mode:** Optional toggle to return validated JSON responses (answer + key_points).
- **Error Handling & Token Tracking:** Gracefully handles API errors/rate limits and tracks cumulative token usage per session.

## Run Locally
pip install -r requirements.txt
set GEMINI_API_KEY=your_api_key_here
streamlit run app.py
