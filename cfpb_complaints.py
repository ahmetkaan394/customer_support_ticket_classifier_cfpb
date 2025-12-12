import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


# CONFIGURATION
FILE_PATH = 'complaints.csv'      
TEXT_COL = 'Consumer complaint narrative' # The input text
LABEL_COL = 'Product' # The actual category to predict

# DATA LOADING AND CLEANING
# The CFPB dataset is massive. We only load the columns we need.
df = pd.read_csv(FILE_PATH, usecols=[TEXT_COL, LABEL_COL], dtype=str)

print(f"Total rows loaded: {len(df)}")

# Merging duplicate categories
# This groups the two confusing categories into one
df[LABEL_COL] = df[LABEL_COL].replace({
    'Credit reporting, credit repair services, or other personal consumer reports': 'Credit Reporting',
    'Credit reporting or other personal consumer reports': 'Credit Reporting'
})

# Dropping rows where the consumer didn't write a story
df = df.dropna(subset=[TEXT_COL])
print(f"Rows with actual text: {len(df)}")

# Filtering for the top 5 categories (this is for demonstration purposes)
topCat = df[LABEL_COL].value_counts().head(5).index
df = df[df[LABEL_COL].isin(topCat)]
print(f"Filtered to Top 5 categories: {list(topCat)}")

# Sampling 
# We sample 50k for development.
if len(df) > 50000:
    print("Dataset is large. Sampling 50,000 rows for faster training...")
    df = df.sample(n=50000, random_state=42)

# PREPROCESSING
def cleanText(text):
    text = str(text).lower()
    text = re.sub(r'x{2,}', '', text)  # Removing redacted XXXX patterns specific to CFPB
    text = re.sub(r'[^a-z\s]', '', text) # Keeping only letters and spaces
    return text

print("Cleaning text (removing 'XXXX' redactions)...")
df['clean_text'] = df[TEXT_COL].apply(cleanText)

# Splitting data
xTrain, xTest, yTrain, yTest = train_test_split(
    df['clean_text'], 
    df[LABEL_COL], 
    test_size=0.2, 
    random_state=42,
    stratify=df[LABEL_COL]
)


# FEATURE ENGINEERING (TF-IDF)
print("Vectorizing text...")

tfidf = TfidfVectorizer(
    stop_words='english', 
    max_features=5000,
    ngram_range=(1, 2) 
)

xTrainTfidf = tfidf.fit_transform(xTrain)
xTestTfidf = tfidf.transform(xTest)


# MODEL TRAINING
print("Training Logistic Regression...")
model = LogisticRegression(max_iter=1000, class_weight='balanced', solver='saga')
model.fit(xTrainTfidf, yTrain)


# EVALUATION
yPrediction = model.predict(xTestTfidf)

print("\n")
print("="*40)
print(f"ACCURACY: {accuracy_score(yTest, yPrediction):.2%}")
print("="*40)
print(classification_report(yTest, yPrediction))


# SHOWING THE RESULTS
def printTopKeywords(vectorizer, clf, class_labels, n=10):
    feature_names = vectorizer.get_feature_names_out()
    print("\n")
    print("="*40)   
    print("WHAT THE MODEL LEARNED (Top Keywords)")
    print("="*40)
    for i, class_label in enumerate(class_labels):
        top_indices = np.argsort(clf.coef_[i])[-n:]
        top_words = [feature_names[j] for j in top_indices]
        print(f"\nCategory: {class_label}")
        print(f"Keywords: {', '.join(top_words)}")

if len(model.classes_) > 2:
    printTopKeywords(tfidf, model, model.classes_, n=7)


# LIVE PREDICTION
print("\n")
print("="*40)
print("TESTING THE MODEL")
print("="*40)

while True:
    userInput = input("\nEnter a complaint (such as 'They charged me wrong fees'): ")
    if userInput.lower() in ['quit', 'exit']:
        break
    
    vec = tfidf.transform([cleanText(userInput)])
    pred = model.predict(vec)[0]
    print(f"Prediction: {pred}\n")