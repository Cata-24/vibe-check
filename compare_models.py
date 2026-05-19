import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

data = {
    'message': [
        "Excelente trabalho equipa, batemos a meta!",
        "Adorei a apresentação de hoje, parabéns a todos.",
        "Mais um dia incrível no escritório, muito produtivo.",
        "Boa tarde, o projeto foi aprovado pelo cliente.",
        "Segue o relatório mensal em anexo para revisão.",
        "A reunião de amanhã mantém-se às 10h?",
        "Fico a aguardar feedback sobre o documento.",
        "Podes enviar-me os ficheiros atualizados?",
        "Estou muito cansado desta pressão constante e prazos curtos.",
        "O meu computador bloqueou outra vez, que frustração enorme.",
        "Não vou conseguir entregar isto a tempo, a carga de trabalho é irrealista.",
        "Infelizmente, perdemos o contrato com aquele fornecedor."
    ],
    'hour': [17, 14, 18, 15, 9, 10, 11, 12, 23, 2, 1, 22],
    'vibe': [
        "Positive", "Positive", "Positive", "Positive",
        "Neutral", "Neutral", "Neutral", "Neutral",
        "Negative", "Negative", "Negative", "Negative"
    ]
}

df = pd.DataFrame(data)

X = df[['message', 'hour']]
y = df['vibe']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    
preprocessor = ColumnTransformer(
    transformers=[
        ('message_processing', CountVectorizer(), 'message'),
        ('hour_processing', 'passthrough', ['hour'])
    ]
)

models = {
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

for name, classifier in models.items():
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    
    print(f"---------------- {name} ----------------")
    print(f"Accuracy: {accuracy:.2f}")
    print(report)