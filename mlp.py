import os
import time
import numpy as np

class TwoLayerMLP:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.W1 = np.random.randn(input_dim, hidden_dim) * (np.sqrt(2.0 / input_dim))

        self.b1 = np.zeros((1, hidden_dim))

        self.W2 = np.random.randn(hidden_dim, output_dim) * (np.sqrt(1.0 / hidden_dim))

        self.b2 = np.zeros((1, output_dim))

    def relu(self, z: np.ndarray) -> np.ndarray:
        ans = np.maximum(0, z)
        return ans

    def softmax(self, z: np.ndarray) -> np.ndarray:

        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        sum_exp_z = np.sum(exp_z, axis=1, keepdims=True)
        ans = exp_z / sum_exp_z
        return ans

    def forward(self, X: np.ndarray) -> np.ndarray:

        self.X = X

        self.Z1 = X @ self.W1 + self.b1

        self.A1 = self.relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2

        self.A2 = self.softmax(self.Z2)

        return self.A2

    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        numofsamples = y_true.shape[0]

        y_pred_clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)

        loss = -(np.sum(y_true * np.log(y_pred_clipped)) / numofsamples)

        return float(loss)

    def backward(self, y_true: np.ndarray):
        numofsamples = y_true.shape[0]
    
        #Layer 2 Gradients
        dZ2 = self.A2 - y_true
        self.dW2 = (self.A1.T @ dZ2) / numofsamples
        self.db2 = np.sum(dZ2, axis=0, keepdims=True) / numofsamples
        
        #Layer 1 Gradients
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)
        
        self.dW1 = (self.X.T @ dZ1) / numofsamples
        self.db1 = np.sum(dZ1, axis=0, keepdims=True) / numofsamples

    def update_params(self, learning_rate: float = 0.01):
        #Update Layer 1 weights and biases
        self.W1 -= learning_rate * self.dW1
        self.b1 -= learning_rate * self.db1
        
        #Update Layer 2 weights and biases
        self.W2 -= learning_rate * self.dW2
        self.b2 -= learning_rate * self.db2

    def train(self, X:np.ndarray, y:np.ndarray, epochs: int = 1000, learning_rate: float = 0.01):

        start_time = time.perf_counter()

        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.loss(y, y_pred)
            self.backward(y)
            self.update_params(learning_rate)

            if epoch % 100 == 0:
                print(f"Epoch {epoch}/{epochs} - Loss = {loss:.4f}")

        end_time = time.perf_counter()
        return end_time - start_time

    def predict(self, X:np.ndarray) -> np.ndarray:
        prob = self.forward(X)
        return np.argmax(prob, axis=1)

    def save_weights(self, filepath: str = "saved_weights.npz"):
        np.savez(
            filepath,
            W1 = self.W1,
            W2 = self.W2,
            b1 = self.b1,
            b2 = self.b2,
            meta = np.array([self.input_dim, self.hidden_dim, self.output_dim])
        )
        print(f"checkpoint saved to {filepath}")

    def load_weights(self, filepath: str = "saved_weights.npz") -> bool:

        if not os.path.exists(filepath):
            print(f"No checkpoint found at {filepath}, starting from scratch")
            return False

        data = np.load(filepath)
        saved_meta = data['meta']

        if saved_meta[0] != self.input_dim or saved_meta[1] != self.hidden_dim or saved_meta[2] != self.output_dim:
            print(f"checkpoint dimensions {saved_meta} don't match the dataset, starting fresh")
            return False

        self.W1, self.b1 = data['W1'], data['b1']
        self.W2, self.b2 = data['W2'], data['b2']
        print(f"Previous weights loaded from {filepath}, resuming training")
        return True

    @staticmethod
    def prepare_data(X_raw: np.ndarray, Y_raw: np.ndarray, numofclasses: int = None):

        X_flat = X_raw.reshape(X_raw.shape[0], -1)

        if X_flat.max() > 1.0:
            X_flat = X_flat / 255.0

        if Y_raw.ndim == 1 or Y_raw.shape[1] == 1:
            Y_labels = Y_raw.ravel().astype(int)

            if numofclasses is None:
                numofclasses = len(np.unique(Y_labels))

            Y_one_hot = np.eye(numofclasses)[Y_labels]
        else:
            Y_one_hot = Y_raw

        return X_flat, Y_one_hot

    

def train_on_any_dataset(X_raw, Y_raw, hidden_dim=64, epochs=1000, lr=0.01, checkpoint_name="saved_weights.npz"):

    X, y = TwoLayerMLP.prepare_data(X_raw, Y_raw)

    numofsamples, input_dim = X.shape
    output_dim = y.shape[1]

    print(f"\n================ DATASET INFO ================")
    print(f"Samples: {numofsamples} | Features: {input_dim} | Classes: {output_dim}")
    print(f"==============================================")

    model = TwoLayerMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)

    model.load_weights(checkpoint_name)

    print(f"Training started")
    training_time = model.train(X, y, epochs, lr)

    model.save_weights(checkpoint_name)
    return model, training_time