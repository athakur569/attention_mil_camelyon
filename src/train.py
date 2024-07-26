import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
from src.attention_mil import AttentionMIL
from src.dataset import CamelyonFeatureDataset
from src.utils import accuracy

def main(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    # Load dataset (fake/demo HDF5 assumed)
    dataset = CamelyonFeatureDataset("data/features.h5")
    dataloader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    model = AttentionMIL(input_dim=cfg["feature_dim"], output_dim=cfg["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])

    for epoch in range(cfg["epochs"]):
        model.train()
        running_loss, accs = 0.0, []
        for features, label in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            features, label = features.to(device), label.to(device)

            optimizer.zero_grad()
            outputs, A = model(features)
            loss = criterion(outputs, label.unsqueeze(0))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            accs.append(accuracy(outputs, label.unsqueeze(0)))

        print(f"Epoch {epoch+1}, Loss: {running_loss/len(dataloader):.4f}, Acc: {sum(accs)/len(accs):.4f}")

    torch.save(model.state_dict(), "attention_mil.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    main("experiments/config.yaml")