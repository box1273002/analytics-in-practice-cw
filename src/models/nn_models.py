import torch
import torch.nn as nn
import numpy.typing as npt
from sklearn.impute import SimpleImputer
from models.common import ModelWrapper
from torch.utils.data import DataLoader
import numpy as np


class FeedForwardNN(nn.Module):
    def __init__(self, n_input: int, n_layers: int, width: int, imputer: SimpleImputer):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(n_input, width),
        ]
        for _ in range(n_layers):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(width, width))
        layers.append(nn.Linear(width, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)
        self.imputer = imputer

    def forward(self, x):
        return self.network(x)


def pytorch_predict_data(model: FeedForwardNN, x: npt.NDArray):
    device = "cpu"

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    model.to(device)

    x_imputed = np.array(model.imputer.transform(x)).astype(np.float32)
    x_tensor = torch.from_numpy(x_imputed).to(device)
    return model.forward(x_tensor).detach().cpu().numpy()


def train_nn(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:

    # Coverting everything into float32 numpy
    imputer = SimpleImputer(strategy="median")
    train_x = imputer.fit_transform(train_x)
    train_y = train_y.astype(np.float64)
    print(train_x.shape, train_x.dtype, np.max(train_x), np.min(train_x))

    n_input = train_x.shape[1]
    width = params["width"]
    n_layers = params["n_layers"]
    lr = params["lr"]
    epochs = 100
    batch_size = 32

    # To tensors and onto device
    X_tensor = torch.from_numpy(train_x)
    y_tensor = torch.from_numpy(train_y).reshape(-1, 1)
    print(
        X_tensor.dtype,
        X_tensor.shape,
        torch.max(X_tensor).item(),
        torch.min(X_tensor).item()
    )

    model = FeedForwardNN(n_input, n_layers, width, imputer)
    criterion = nn.BCELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr
    )
    print(X_tensor.device)

    for epoch in range(epochs):
        indices = torch.randperm(X_tensor.size(0))
        for start in range(0, X_tensor.size(0), batch_size):
            # batch_indices = indices[start:start + batch_size]

            # Forward pass
            predictions = model.forward(X_tensor)

            # Calculate loss
            loss = criterion(predictions, y_tensor)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    return ModelWrapper(model, pytorch_predict_data)
