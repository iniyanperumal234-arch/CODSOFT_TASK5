"""Streamlit interface for the character-level LSTM text generator."""
import streamlit as st
from generate import generate_text

st.set_page_config(page_title="Character-Level Text Generator", page_icon="✍️", layout="centered")
st.title("Character-Level Text Generator")
st.write(
    "Generate a continuation from a starting phrase using an LSTM model "
    "trained to predict text one character at a time."
)

with st.sidebar:
    st.header("Generation settings")
    length = st.slider("New characters", min_value=50, max_value=1000, value=250, step=50)
    temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.1,
                            help="Lower values are more predictable; higher values are more varied.")
    top_k = st.selectbox("Sampling method", options=[3, 5, 10, 0], index=1,
                         format_func=lambda value: "All characters" if value == 0 else f"Top-{value}")

seed = st.text_input("Starting text", value="machine learning")
if st.button("Generate text", type="primary", use_container_width=True):
    try:
        with st.spinner("Generating text..."):
            st.session_state["generated_text"] = generate_text(seed, length, temperature, top_k)
        st.success("Text generated.")
    except Exception as error:
        st.error(str(error))

if st.session_state.get("generated_text"):
    st.subheader("Generated result")
    st.text_area("Generated text", value=st.session_state["generated_text"], height=280)
    st.download_button(
        "Download generated text",
        data=st.session_state["generated_text"],
        file_name="generated_text.txt",
        mime="text/plain",
    )

st.divider()
st.caption(
    "Educational demonstration: this small character-level model can produce imperfect "
    "or repetitive text. Generated content is not verified factual information."
)
