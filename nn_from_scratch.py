"""
Neural Network From Scratch (NumPy Only)

Dataset: Breast Cancer Wisconsin
Task: Binary Classification
Accuracy: ~97%

Author: Salman Mhaskar
"""

# ============================
# Imports
# ============================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================
# Configuration
# ============================

INPUT_SIZE = 30
HIDDEN_SIZE = 16
OUTPUT_SIZE = 1

LEARNING_RATE = 0.01
EPOCHS = 3000
RANDOM_SEED = 42


# ============================
# Data Loading & Preprocessing
# ============================

def load_data():
    """Load and preprocess dataset"""

    data = load_breast_cancer()

    X = data.data
    y = data.target.reshape(-1, 1)

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train/Test split
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )


# ============================
# Neural Network Class
# ============================

class NeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size):

        np.random.seed(RANDOM_SEED)

        # Weights & Biases
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))


    # ------------------------
    # Activation Functions
    # ------------------------

    def relu(self, x):
        return np.maximum(0, x)

    def relu_deriv(self, x):
        return (x > 0).astype(float)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))


    # ------------------------
    # Forward Pass
    # ------------------------

    def forward(self, X):

        z1 = X @ self.W1 + self.b1
        a1 = self.relu(z1)

        z2 = a1 @ self.W2 + self.b2
        y_pred = self.sigmoid(z2)

        return z1, a1, z2, y_pred


    # ------------------------
    # Loss Function (MSE)
    # ------------------------

    def loss(self, y, y_pred):
        return np.mean((y - y_pred) ** 2)


    # ------------------------
    # Training
    # ------------------------

    def train(self, X, y, lr, epochs):

        losses = []

        for epoch in range(epochs):

            # Forward pass
            z1, a1, z2, y_pred = self.forward(X)

            loss = self.loss(y, y_pred)
            losses.append(loss)

            # Backpropagation
            dL = y_pred - y

            dW2 = a1.T @ dL
            db2 = np.sum(dL, axis=0, keepdims=True)

            da1 = dL @ self.W2.T
            dz1 = da1 * self.relu_deriv(z1)

            dW1 = X.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            # Update weights
            self.W2 -= lr * dW2
            self.b2 -= lr * db2

            self.W1 -= lr * dW1
            self.b1 -= lr * db1

            # Logging
            if epoch % 300 == 0:
                print(f"Epoch {epoch} | Loss: {loss:.4f}")

        return losses


    # ------------------------
    # Prediction
    # ------------------------

    def predict(self, X):

        _, _, _, y_pred = self.forward(X)

        return (y_pred > 0.5).astype(int)



# ============================
# Visualization
# ============================

def plot_loss(losses):

    plt.plot(losses)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.show()


# ============================
# Main Execution
# ============================

def main():

    # Load data
    X_train, X_test, y_train, y_test = load_data()

    print("Train Shape:", X_train.shape)
    print("Test Shape :", X_test.shape)


    # Initialize model
    model = NeuralNetwork(
        INPUT_SIZE,
        HIDDEN_SIZE,
        OUTPUT_SIZE
    )


    # Train
    losses = model.train(
        X_train,
        y_train,
        LEARNING_RATE,
        EPOCHS
    )


    # Plot learning curve
    plot_loss(losses)


    # Evaluate
    preds = model.predict(X_test)

    accuracy = np.mean(preds == y_test)

    print("\nTest Accuracy:", accuracy)


# ============================
# Run
# ============================

if __name__ == "__main__":
    main()
