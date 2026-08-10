import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

print("Fetching MNIST dataset...")
X_raw, y_raw = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='liac-arff')

X_subset, y_subset = X_raw[:2000], y_raw[:2000].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_subset, y_subset, test_size=0.2, random_state=42
)

X_train_tensor = torch.tensor(X_train, dtype = torch.float32) / 255.0          # converting arrays to tensors
X_test_tensor = torch.tensor(X_test, dtype = torch.float32) / 255.0

y_train_tensor = torch.tensor(y_train, dtype = torch.long)
y_test_tensor = torch.tensor(y_test, dtype = torch.long)

class pytorchMLP(nn.Module):                                                    # class creation for forward pass
    def __init__(self, input_dim=784, hidden_dim=128, output_dim=10):

        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.network(x)

model = pytorchMLP(input_dim=784, hidden_dim=170, output_dim=10)         # model instantiation
criteria = nn.CrossEntropyLoss()                                         # loss calculation      
optimizer = optim.SGD(model.parameters(), lr=0.009)                      # parameter tracking

checkpoint_path = "pytorch_weights.pt"

if os.path.exists(checkpoint_path):                        # checking for trained weights
    model.load_state_dict(torch.load(checkpoint_path))
    print(f"Loaded existing weights from {checkpoint_path}. Resuming training!")
else:
    print("No checkpoint found. Starting training from scratch!")

epochs = 2800

start_time = time.perf_counter()

for epoch in range(epochs):                                  # training loop
    optimizer.zero_grad()

    outputs = model(X_train_tensor)

    loss = criteria(outputs, y_train_tensor)

    loss.backward()

    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}/{epochs} - Loss = {loss:.4f}")

end_time = time.perf_counter()

torch.save(model.state_dict(), checkpoint_path)     # trained weights saving
print(f"Saved trained weights to {checkpoint_path}")

with torch.no_grad():                               # testing trained weights
    test_outputs = model(X_test_tensor)

    predictions = torch.argmax(test_outputs, dim=1)

    accuracy = (predictions == y_test_tensor).float().mean() * 100

    print(f"Accuracy: {accuracy:.2f}%")
    print("\n--- Visualization ---")
    for i in range(9):
        print(f"Sample #{i+1} | True Digit: {y_test[i]} | Model Predicted: {predictions[i]}")
    print(f"Training time: {end_time - start_time:.2f} seconds")