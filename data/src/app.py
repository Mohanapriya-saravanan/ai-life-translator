import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("data/sample_messages.csv")

X = data["message"]
y = data["label"]

# Vectorize text
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vectorized, y)

# Predict function
def classify_message(msg):
    msg_vec = vectorizer.transform([msg])
    prediction = model.predict(msg_vec)[0]
    return prediction

# Test
if __name__ == "__main__":
    test_msg = "Your account will be suspended today"
    print("Message:", test_msg)
    print("Prediction:", classify_message(test_msg))

