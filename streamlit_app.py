# Shows digits.html as a full-window Streamlit app.   streamlit run streamlit_app.py
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Digit reader", layout="wide")
# 3.75rem is the height of the bar Streamlit puts on top of a hosted app.
st.html("<style>.stApp iframe { position: fixed; inset: 3.75rem 0 0; width: 100vw; height: calc(100dvh - 3.75rem); border: 0; }</style>")
st.iframe(Path(__file__).with_name("digits.html"), height=800, alt="Draw a digit and watch the neural network read it")
