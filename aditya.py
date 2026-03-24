import streamlit as st
import cv2
import numpy as np

st.title("Smart Traffic and Accident Management System")

st.write("This is a live demo of my traffic and accident detection project.")
uploaded_file = st.file_uploader("Upload a traffic image", type=["jpg","png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)