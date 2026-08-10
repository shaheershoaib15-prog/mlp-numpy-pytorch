import mlp
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# 1. Fetch real MNIST handwritten digits
print("Fetching MNIST dataset...")
X_raw, y_raw = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='liac-arff')

# Take a subset of 2,000 samples for quick training on CPU
X_subset, y_subset = X_raw[:2000], y_raw[:2000].astype(int)

# Split into Train (80%) and Test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X_subset, y_subset, test_size=0.2, random_state=42
)

# 2. Train custom NumPy MLP pipeline
# 784 inputs -> 170 hidden units -> 10 output classes (digits 0-9)
model, training_time = mlp.train_on_any_dataset(
    X_raw=X_train, 
    Y_raw=y_train, 
    hidden_dim=170, 
    epochs=2800, 
    lr=0.0085, 
    checkpoint_name="mnist_weights.npz"
)

# 3. Preprocess the unseen Test set
X_test_flat, y_one_hot_flat = mlp.TwoLayerMLP.prepare_data(X_test, y_test, numofclasses=10)

# 4. Generate Predictions on unseen Test data
predictions = model.predict(X_test_flat)

# 5. Evaluate and Visualize
accuracy = np.mean(predictions == y_test) * 100
print(f"\nTest Set Accuracy: {accuracy:.2f}%")

print("\n--- Visualization ---")
for i in range(9):
    print(f"Sample #{i+1} | True Digit: {y_test[i]} | Model Predicted: {predictions[i]}")
print(f"Training time: {training_time:.2f} seconds")