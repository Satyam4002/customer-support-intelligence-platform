
import joblib

# Load the saved classifier
model = joblib.load("models/ticket_classifier.pkl")

# Load the saved TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

print("Saved model loaded successfully!")
print("Saved TF-IDF vectorizer loaded successfully!")


# Enter a new support ticket
new_ticket = [
    "I was charged twice for the same invoice."
]

# Convert the ticket into TF-IDF features
ticket_tfidf = vectorizer.transform(new_ticket)

# Predict the ticket category
prediction = model.predict(ticket_tfidf)

# Display the result
print("\nNEW SUPPORT TICKET")
print("------------------")
print("Ticket:", new_ticket[0])
print("Predicted Category:", prediction[0])
