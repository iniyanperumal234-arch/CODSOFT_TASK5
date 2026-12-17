"""Small browser interface for the trained text generator (Streamlit)."""
import streamlit as st
from generate import generate_text

st.set_page_config(page_title="Character-Level Text Generator", page_icon="✍️")
st.title("Character-Level Text Generation")
st.write("Generate new text one character at a time using an LSTM neural network.")

seed = st.text_input("Starting text", value="machine learning")
length = st.slider("New characters", min_value=50, max_value=1000, value=300, step=50)
temperature = st.slider("Creativity (temperature)", min_value=0.2, max_value=1.5, value=0.8, step=0.1)
top_k = st.selectbox("Sampling", options=[0, 3, 5, 10], index=0,
                     format_func=lambda value: "Standard sampling" if value == 0 else f"Top-{value} sampling")

if st.button("Generate text", type="primary"):
    if not seed:
        st.warning("Enter starting text.")
    else:
        try:
            with st.spinner("Generating..."):
                result = generate_text(seed, length, temperature, top_k)
            st.subheader("Generated result")
            st.text_area("Output", value=result, height=300)
            st.download_button("Download generated text", data=result,
                               file_name="generated_text.txt", mime="text/plain")
        except Exception as error:
            st.error(str(error))

st.caption("This project generates text, not handwriting images or pen-stroke drawings.")
