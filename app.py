import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

st.set_page_config(page_title="Vibe Check", page_icon="📊", layout="centered")

@st.cache_resource
def train_model():
    data = {
        'mensagem': [
            "Excelente trabalho equipa, batemos a meta!",
            "Adorei a apresentação de hoje, parabéns a todos.",
            "Mais um dia incrível no escritório, muito produtivo.",
            "Segue o relatório mensal em anexo para revisão.",
            "A reunião de amanhã mantém-se às 10h?",
            "Fico a aguardar feedback sobre o documento.",
            "Estou muito cansado desta pressão constante e prazos curtos.",
            "O meu computador bloqueou outra vez, que frustração enorme.",
            "Não vou conseguir entregar isto a tempo, a carga de trabalho é irrealista."
        ],
        'hora': [
            17, 14, 18,
            9, 10, 11,
            23, 2, 1
        ],
        'sentimento': [
            "Positivo", "Positivo", "Positivo", 
            "Neutro", "Neutro", "Neutro", 
            "Negativo", "Negativo", "Negativo"
        ]
    }
    df = pd.DataFrame(data)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('message_processing', CountVectorizer(), 'mensagem'),
            ('hour_processing', 'passthrough', ['hora'])
        ]
    )
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', MultinomialNB())
    ])
    
    model.fit(df[['mensagem', 'hora']], df['sentimento'])
    
    return model, model.classes_

model_nb, classes = train_model()

st.title("Vibe Check")
st.divider()

st.subheader("Message Test")
col1, col2 = st.columns([3, 1])

with col1:
    message_input = st.text_area("Write the message:", placeholder="Insert the text here...")
with col2:
    hour_input = st.time_input("Time sent:")

if st.button("Vibe check", use_container_width=True):
    if message_input.strip() == "":
        st.warning("Write a valid message")
    else:
        input_data = pd.DataFrame({
            'mensagem': [message_input],
            'hora': [hour_input.hour]
        })
        
        prediction = model_nb.predict(input_data)[0]
        probabilities = model_nb.predict_proba(input_data)[0]
        
        st.divider()
        st.subheader("Result")
        
        if prediction == "Positivo":
            st.success(f"Vibe Detected: **{prediction}** 🟢")
        elif prediction == "Neutro":
            st.info(f"Vibe Detected: **{prediction}** ⚪")
        else:
            st.error(f"Vibe Detected: **{prediction}** 🔴")
        
        st.write("### Probabilities")
        df_probs = pd.DataFrame({
            "Category": classes,
            "Probability (%)": [round(p * 100, 2) for p in probabilities]
        }).set_index("Category")
        
        st.bar_chart(df_probs)