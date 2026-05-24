import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import os

st.set_page_config(page_title="Vibe Check - Deep Learning", page_icon="🧠", layout="centered")

@st.cache_resource
def train_model():
    # Load dataset. Fallback to a small dummy dataset if dataset.csv is missing in the directory.
    if os.path.exists("dataset.csv"):
        df = pd.read_csv("dataset.csv")
    else:
        st.warning("⚠️ 'dataset.csv' not found. Training on a small default sample.")
        data = {
            'message': [
                "Excelente trabalho equipa, batemos a meta!",
                "Adorei a apresentação de hoje, parabéns a todos.",
                "A reunião de amanhã mantém-se às 10h?",
                "Segue o relatório mensal em anexo para revisão.",
                "Estou muito cansado desta pressão constante e prazos curtos.",
                "O meu computador bloqueou outra vez, que frustração enorme."
            ],
            'hour': [17, 14, 10, 9, 23, 2],
            'vibe': ["Positive", "Positive", "Neutral", "Neutral", "Negative", "Negative"]
        }
        df = pd.DataFrame(data)
    
    # 1. Preprocessor uses TfidfVectorizer for text (better for Neural Networks)
    preprocessor = ColumnTransformer(
        transformers=[
            ('message_processing', TfidfVectorizer(), 'message'),
            ('hour_processing', OneHotEncoder(handle_unknown='ignore'), ['hour'])
        ]
    )
    
    # 2. Pipeline uses the Multilayer Perceptron (MLP) Artificial Neural Network
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42))
    ])
    
    # Train the model
    model.fit(df[['message', 'hour']], df['vibe'])
    
    return model, model.classes_

# Initialize training
model_mlp, classes = train_model()

# --- UI Setup ---
st.title("🧠 Vibe Check")
st.markdown("**Deep Learning Edition** - Powered by a *Multilayer Perceptron (MLP)* and *TF-IDF*.")
st.divider()

st.subheader("Message Test")
col1, col2 = st.columns([3, 1])

with col1:
    message_input = st.text_area("Write the message:", placeholder="Insert the text here...")
with col2:
    hour_input = st.time_input("Time sent:")

if st.button("Vibe Check", use_container_width=True):
    if message_input.strip() == "":
        st.warning("Write a valid message")
    else:
        # Format the user input into a DataFrame
        input_data = pd.DataFrame({
            'message': [message_input],
            'hour': [hour_input.hour]
        })
        
        # Predict Vibe and Probabilities
        prediction = model_mlp.predict(input_data)[0]
        probabilities = model_mlp.predict_proba(input_data)[0]
        
        st.divider()
        st.subheader("Result")
        
        # Display Result Label
        if prediction == "Positive":
            st.success(f"Vibe Detected: **{prediction}**")
        elif prediction == "Neutral":
            st.info(f"Vibe Detected: **{prediction}**")
        else:
            st.error(f"Vibe Detected: **{prediction}**")
        
        # Display Neural Network confidence chart
        st.write("### Neural Network Confidence")
        df_probs = pd.DataFrame({
            "Category": classes,
            "Probability (%)": [round(p * 100, 2) for p in probabilities]
        }).set_index("Category")
        
        st.bar_chart(df_probs)