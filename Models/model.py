import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Load the cleaned synthetic data
data = pd.read_csv("C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/cleaned_synthetic_data.csv")

# Focus on time-series relevant columns
features = ['page_number', 'frequency', 'latency']
data = data[features]

# Normalize the data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Define a function to create sequences
def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size][0])  # Predicting 'page_number'
    return np.array(X), np.array(y)

# Create sequences
window_size = 5
X, y = create_sequences(scaled_data, window_size)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build LSTM model
model = Sequential([
    LSTM(64, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])),
    Dense(1)  # Output is next page number
])
model.compile(optimizer='adam', loss='mse')

# Train the model
history = model.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test))

# Plot training history
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("LSTM Training Loss")
plt.legend()
plt.show()

# Predict
predictions = model.predict(X_test)
predicted_pages = scaler.inverse_transform(np.hstack((predictions, np.zeros((len(predictions), 2)))))[:,0]
actual_pages = scaler.inverse_transform(np.hstack((y_test.reshape(-1, 1), np.zeros((len(y_test), 2)))))[:,0]

# Show some predictions
print("\n Sample Predictions:")
for i in range(10):
    print(f"Predicted: {predicted_pages[i]:.2f}, Actual: {actual_pages[i]:.2f}")

#  Create test results DataFrame for analysis
page_numbers = [seq[-1][0] for seq in X_test]  # original 'page_number' is at index 0
test_results = pd.DataFrame({
    "page_number": page_numbers,
    "predicted_access_score": predictions.flatten(),
    "actual_access_score": y_test.flatten()
})

#  Group by page and rank by predicted score
page_scores = test_results.groupby("page_number")["predicted_access_score"].mean().reset_index()
pages_to_evict = page_scores.sort_values(by="predicted_access_score").head(5)

print("\n Pages suggested for replacement (least likely to be accessed):")
print(pages_to_evict)

#  Simulate hits/misses
threshold = 0.5
test_results["predicted_hit"] = (test_results["predicted_access_score"] >= threshold).astype(int)
test_results["actual_hit"] = (test_results["actual_access_score"] >= threshold).astype(int)

accuracy = accuracy_score(test_results["actual_hit"], test_results["predicted_hit"])
print(f"\n Prediction Accuracy (Hit vs Miss): {accuracy:.2f}")
