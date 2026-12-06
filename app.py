import os

import streamlit as st
from groq import Groq

st.set_page_config(page_title="Groq LLM Chat", page_icon="⚡", layout="centered")
st.title("⚡ Groq LLM Chat")

FALLBACK_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
NON_CHAT_HINTS = ("whisper", "tts", "guard", "embed", "transcribe")


def get_api_key() -> str | None:
    """Prefer Streamlit secrets, then env var, then user input in the sidebar."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def list_chat_models(api_key: str) -> list[str]:
    """Fetch currently available models from Groq so the list never goes stale."""
    try:
        client = Groq(api_key=api_key)
        ids = [m.id for m in client.models.list().data]
        chat = sorted(i for i in ids if not any(h in i.lower() for h in NON_CHAT_HINTS))
        return chat or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password", help="Get one at console.groq.com")

    if api_key:
        models = list_chat_models(api_key)
        model = st.selectbox("Model", models)
    else:
        model = None

    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max tokens", 128, 4096, 1024, 128)
    system_prompt = st.text_area(
        "System prompt",
        "You are a helpful, concise assistant.",
        height=100,
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not api_key:
    st.info("Add your Groq API key in the sidebar (or in Streamlit secrets) to start.")
    st.stop()

client = Groq(api_key=api_key)

# ---------------- Chat state ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- Chat loop ----------------
if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages

    def token_stream():
        stream = client.chat.completions.create(
            model=model,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            yield chunk.choices[0].delta.content or ""

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(token_stream())
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Request failed: {e}")
