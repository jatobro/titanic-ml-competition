import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(6, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return torch.sigmoid(logits)


class TitanicDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        df = df.select_dtypes(include="number").fillna(0)

        self.X = torch.tensor(df.drop(columns=["Survived"]).values, dtype=torch.float32)
        self.y = torch.tensor(df["Survived"].values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


device = (
    torch.accelerator.current_accelerator().type if torch.cuda.is_available() else "cpu"
)


def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred.squeeze(), y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        loss, current = loss.item(), (batch + 1) * len(X)
        print(f"loss: {loss:>7f} [{current:>5d}/{size:>5d}]")


def main():
    print(f"Using {device} device")

    model = NeuralNetwork().to(device)
    print(model)

    train_dataset = TitanicDataset(csv_file="data/train.csv")
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    for X, y in train_dataloader:
        print(f"Shape of X: {X.shape}")
        print(f"Shape of y: {y.shape}")
        break

    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 5
    for t in range(epochs):
        print(f"Epoch {t + 1}")
        train(train_dataloader, model, loss_fn, optimizer)


if __name__ == "__main__":
    main()
