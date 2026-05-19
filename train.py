import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

file_name = "untitled spreadsheet.xlsx"
df = pd.read_excel(file_name, header=None, names=['question', 'answer'])
print(df)
x = df['question'].astype(str)
y = df['answer'].astype(str)
model = Pipeline([('tfidf', TfidfVectorizer()), ('classifier', MultinomialNB())])
model.fit(x, y)
joblib.dump(model, 'model.pkl')
print("Model trained and saved as model.pkl")   