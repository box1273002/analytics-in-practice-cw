import torch
import torch.nn as nn
import numpy.typing as npt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from models.common import ModelWrapper
import numpy as np


class FeedForwardNN(nn.Module):
    def __init__(self, n_input: int, n_layers: int, width: int, pipeline: Pipeline):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(n_input, width),
        ]
        for _ in range(n_layers):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(width, width))
        layers.append(nn.Linear(width, 1))

        self.network = nn.Sequential(*layers)
        self.pipeline = pipeline

    def forward(self, x):
        return self.network(x)


def pytorch_predict_data(model: FeedForwardNN, x: npt.NDArray):

    x_imputed = np.array(model.pipeline.transform(x)).astype(np.float32)
    x_tensor = torch.from_numpy(x_imputed)
    return torch.sigmoid(model(x_tensor)).detach().cpu().numpy()


def train_nn(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:

    # Transforming
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    train_x = pipeline.fit_transform(train_x).astype(np.float32)
    train_y = train_y.astype(np.float32)

    n_input = train_x.shape[1]
    width = params["width"]
    n_layers = params["n_layers"]
    lr = params["lr"]
    epochs = params["epochs"]
    batch_size = params["batch_size"]
    l2_lambda = params["l2_lambda"]

    # To tensors and onto device
    X_tensor = torch.from_numpy(train_x)
    y_tensor = torch.from_numpy(train_y).reshape(-1, 1)

    model = FeedForwardNN(n_input, n_layers, width, pipeline)
    model.network
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr,
        weight_decay=l2_lambda
    )

    for epoch in range(epochs):
        epoch_loss = 0
        num_batches = 0
        indices = torch.randperm(X_tensor.size(0))
        for start in range(0, X_tensor.size(0), batch_size):
            batch_indices = indices[start:start + batch_size]
            X_batch, y_batch = X_tensor[batch_indices], y_tensor[batch_indices]

            # Forward pass
            predictions = model.forward(X_batch)

            # Calculate loss
            loss = criterion(predictions, y_batch)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1

        if epoch % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]")
            print(f"Epoch Loss: {epoch_loss / num_batches:.4f}")
    return ModelWrapper(model, pytorch_predict_data)
