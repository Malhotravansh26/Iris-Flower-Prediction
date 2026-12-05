
import os
import joblib
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

os.makedirs("model", exist_ok=True)

# Load built-in Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
encoder = LabelEncoder()
encoder.fit(iris.target_names)
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# One-hot encoding
y_train = to_categorical(y_train, 3)
y_test = to_categorical(y_test, 3)

# Neural Network
model = Sequential([
    Dense(16, input_dim=4, activation='relu'),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Training
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.2
)

# Evaluation
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# Save model and scaler
model.save("model/iris_model.keras")
joblib.dump(scaler, "model/scaler.joblib")

print("Model successfully saved!")
joblib.dump(encoder, "model/label_encoder.joblib")