# main.py
# 📰 Fake News Detection (Quick ML Project)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def build_demo_df():
    # Demo dataset (you can replace this later with a Kaggle CSV)
    data = {
        'text': [
            'Donald Trump says vaccines cause autism',
            'NASA announces new mission to Jupiter',
            'Aliens have landed on Earth, scientists confirm!',
            'Stock markets hit record highs this week',
            'COVID-19 vaccine proven safe by WHO',
            'Fake article claims moon is made of cheese',
            'Apple releases new AI-powered iPhone',
            'Man claims time travel from year 3000',
            'Study shows dark chocolate improves memory',
            'Celebrity endorses miracle weight loss pill'
        ],
        'label': ['FAKE', 'REAL', 'FAKE', 'REAL', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE']
    }
    return pd.DataFrame(data)

def main():
    print("🚀 Starting Fake News Detection demo...")
    df = build_demo_df()

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.3, random_state=42
    )

    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)
    tfidf_train = tfidf.fit_transform(X_train)
    tfidf_test = tfidf.transform(X_test)

    # Train model
    pac = PassiveAggressiveClassifier(max_iter=100, random_state=42)
    pac.fit(tfidf_train, y_train)

    # Predictions
    y_pred = pac.predict(tfidf_test)
    acc = accuracy_score(y_test, y_pred)
    print(f'✅ Model Accuracy: {round(acc*100, 2)}%')

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=['FAKE', 'REAL'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['FAKE', 'REAL'],
                yticklabels=['FAKE', 'REAL'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("📊 Saved confusion_matrix.png")

    # Test custom inputs
    samples = [
        "Government confirms discovery of new exoplanet",
        "Scientists say aliens built the pyramids",
        "Apple announces AI laptop with mind control feature"
    ]
    preds = pac.predict(tfidf.transform(samples))
    print("\nSample predictions:")
    for s, p in zip(samples, preds):
        print(f'📰 {s}\n🔎 Prediction: {p}\n')

if __name__ == "__main__":
    main()
