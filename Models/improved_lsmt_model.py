import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# Load the cleaned synthetic data
df = pd.read_csv("C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/cleaned_synthetic_data.csv")

# Feature Engineering
# Convert timestamp to hour
if 'timestamp' in df.columns:
    df['hour'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.hour.fillna(0).astype(int)

# Encode access_type if available
if 'access_type' in df.columns:
    le = LabelEncoder()
    df['access_type_encoded'] = le.fit_transform(df['access_type'])

# Select and clean features
features = ['page_number', 'frequency', 'latency', 'duration', 'hour']
if 'access_type_encoded' in df.columns:
    features.append('access_type_encoded')

# Drop rows with missing values in selected features
df = df.dropna(subset=features)

# Define labels for classification: 1 if frequency >= 0.5, else 0
labels = (df['frequency'] >= 0.5).astype(int)

# Normalize features
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(df[features])

# Create sequences
window_size = 10
X, y = [], []
for i in range(len(scaled_features) - window_size):
    X.append(scaled_features[i:i+window_size])
    y.append(labels.iloc[i+window_size])

X, y = np.array(X), np.array(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build stacked LSTM model with Dropout
model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(32),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification output
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Early stopping to avoid overfitting
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[es]
)

# Evaluate performance
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n Final Accuracy on Test Data: {accuracy:.2f}")

# Plot training history
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Training History")
plt.xlabel("Epochs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("lstm_training_metrics.png")
plt.show()

# Predict and show some results
y_pred = (model.predict(X_test) >= 0.5).astype(int)
print("\n Sample Predictions (Predicted vs Actual):")
for i in range(10):
    print(f"Predicted: {y_pred[i][0]}, Actual: {y_test[i]}")

# Final accuracy
print(f"\n Classification Accuracy: {accuracy_score(y_test, y_pred):.2f}")
