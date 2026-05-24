import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os

if os.path.exists("dataset.csv"):
    df = pd.read_csv("dataset.csv")
else:
    raise FileNotFoundError("dataset.csv missing.")

X = df[['message', 'hour']]
y = df['vibe']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

preprocessor_combined = ColumnTransformer(
    transformers=[
        ('message_processing', CountVectorizer(), 'message'),
        ('hour_processing', OneHotEncoder(handle_unknown='ignore'), ['hour'])
    ]
)

preprocessor_text_only = ColumnTransformer(
    transformers=[
        ('message_processing', CountVectorizer(), 'message')
    ]
)

models = {
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(random_state=0)
}

print("================== Performance Comparison Report ==================")
for name, classifier in models.items():
    pipeline_a = Pipeline([('preprocessor', preprocessor_combined), ('classifier', classifier)])
    pipeline_a.fit(X_train, y_train)
    y_pred_a = pipeline_a.predict(X_test)
    
    acc_a = accuracy_score(y_test, y_pred_a)
    report_a = classification_report(y_test, y_pred_a, output_dict=True, zero_division=0)
    macro_a = report_a['macro avg'] 
    
    pipeline_b = Pipeline([('preprocessor', preprocessor_text_only), ('classifier', classifier)])
    pipeline_b.fit(X_train[['message']], y_train)
    y_pred_b = pipeline_b.predict(X_test)
    
    acc_b = accuracy_score(y_test, y_pred_b)
    report_b = classification_report(y_test, y_pred_b, output_dict=True, zero_division=0)
    macro_b = report_b['macro avg']

    print(f"\n--- {name} ---")
    print(f"  [Text + Hour] Accuracy: {acc_a:.2f} | Precision: {macro_a['precision']:.2f} | Recall: {macro_a['recall']:.2f} | F1-Score: {macro_a['f1-score']:.2f}")
    print(f"  [Text Only]   Accuracy: {acc_b:.2f} | Precision: {macro_b['precision']:.2f} | Recall: {macro_b['recall']:.2f} | F1-Score: {macro_b['f1-score']:.2f}")