import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Iris Classifier", page_icon="🌸", layout="wide")

@st.cache_resource
def load_artifacts():
    model = load_model("model/iris_model.keras")
    scaler = joblib.load("model/scaler.joblib")
    encoder = joblib.load("model/label_encoder.joblib")
    return model, scaler, encoder

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#f5f8ff 0%,#eef7f5 100%);}
.block-container {max-width: 1050px; padding-top: 2.2rem;}
.hero {padding: 2rem 2.2rem; border-radius: 22px; background: linear-gradient(115deg,#102a43,#176b87); color:white; margin-bottom:1.5rem;}
.hero h1 {font-size:2.5rem; margin:0;}
.hero p {color:#d7eaf2; margin:.5rem 0 0;}
.result {padding:1.4rem; border-radius:18px; background:#e2f4eb; border:1px solid #b7e2ca;}
.small-muted {color:#617487;}
</style>
<div class="hero">
<h1>🌸 Iris Flower Classifier</h1>
<p>Predict the Iris species using a trained deep-learning model.</p>
</div>
""", unsafe_allow_html=True)

st.write("### Enter flower measurements")
st.caption("Measurements are in centimetres. Adjust the values and click Predict.")
left, right = st.columns(2)
with left:
    sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1, step=0.1)
    sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
with right:
    petal_length = st.number_input("Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4, step=0.1)
    petal_width = st.number_input("Petal width (cm)", min_value=0.0, max_value=10.0, value=0.2, step=0.1)

if st.button("🔍 Predict species", type="primary", use_container_width=True):
    try:
        model, scaler, encoder = load_artifacts()
        values = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float)
        scaled = scaler.transform(values)
        probabilities = model.predict(scaled, verbose=0)[0]
        class_index = int(np.argmax(probabilities))
        species = encoder.inverse_transform([class_index])[0]
        confidence = float(probabilities[class_index]) * 100

        st.markdown("---")
        st.markdown(f"""
        <div class="result">
          <div class="small-muted">PREDICTED SPECIES</div>
          <h2 style="color:#155b3b;margin:.3rem 0;">{species.title()} 🌼</h2>
          <div style="font-size:1.1rem;color:#245c43;">Confidence: <b>{confidence:.2f}%</b></div>
        </div>
        """, unsafe_allow_html=True)
        st.write("### Class probabilities")
        for name, probability in zip(encoder.classes_, probabilities):
            st.progress(float(probability), text=f"{str(name).title()}: {probability*100:.2f}%")
    except FileNotFoundError:
        st.error("Model files are missing. Run `python train_model.py` first.")
    except Exception as error:
        st.error(f"Could not make prediction: {error}")

st.markdown("---")
st.caption("Built with Python, Streamlit, TensorFlow/Keras and scikit-learn.")
