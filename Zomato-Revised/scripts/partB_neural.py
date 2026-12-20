"""Compare a small feed-forward network with the saved cancellation model."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from src.report import report, table
from src.risk import metrics, sweep
from src.features import INPUTS

torch.manual_seed(42)
torch.set_num_threads(1)
train = pd.read_csv("data/train.csv")
dev, val = train_test_split(
    train, test_size=0.2, random_state=42, stratify=train.cancelled
)
champion = joblib.load("models/cancel_pipeline.joblib")
pre = champion[:2]


# Reuse the fitted transformer so both models see the same feature columns.
def tensors(df):
    return torch.tensor(pre.transform(df[INPUTS]), dtype=torch.float32), torch.tensor(
        df.cancelled.values, dtype=torch.float32
    )


x, y = tensors(dev)
v, w = tensors(val)
d = x.shape[1]


class RiskNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x).flatten()


net = RiskNet(d)
calculated = (d + 1) * 64 + (64 + 1) * 32 + 33 + 2 * (64 + 32)
counted = sum(p.numel() for p in net.parameters())
assert calculated == counted
loader = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
criterion = nn.BCEWithLogitsLoss(pos_weight=(1 - y).sum() / y.sum())
optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", patience=2, factor=0.5
)
checkpoint = "models/cancel_mlp.pt"
best, history = -1, []
for epoch in range(1, 61):
    net.train()
    total = 0
    for features, labels in loader:
        optimizer.zero_grad()
        logits = net(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
    net.eval()
    with torch.no_grad():
        scores = net(v)
        ap = average_precision_score(w.numpy(), scores.sigmoid().numpy())
    history.append([epoch, total / len(y), ap, optimizer.param_groups[0]["lr"]])
    schedule.step(ap)
    if ap > best:
        best, best_epoch, saved = ap, epoch, scores.clone()
        torch.save(net.state_dict(), checkpoint)
    if epoch - best_epoch >= 8:
        break

restored = RiskNet(d)
restored.load_state_dict(torch.load(checkpoint, weights_only=True))
restored.eval()
with torch.no_grad():
    error = (restored(v) - saved).abs().max().item()
    assert error <= 1e-6
    threshold = min(
        sweep(w.numpy(), saved.sigmoid().numpy()), key=lambda r: r["INR_1000"]
    )["threshold"]
    test = pd.read_csv("data/test.csv")
    u, z = tensors(test)
    p = restored(u).sigmoid().numpy()
config = json.loads(Path("models/cancel_threshold.json").read_text())
rows = [
    dict(
        model=config["model"],
        **metrics(
            z.numpy(), champion.predict_proba(test[INPUTS])[:, 1], config["threshold"]
        ),
    ),
    dict(model="MLP", **metrics(z.numpy(), p, threshold)),
]
summary = f"Test AP {rows[0]['PR_AUC']:.4f} for {config['model']} and {rows[1]['PR_AUC']:.4f} for the network."
tree_result, neural_result = rows
report(
    "partB_neural_challenger",
    "# Did the neural network improve cancellation detection?",
    f"**Keep {config['model']} for now.** On the same {len(test):,} test orders, the network caught {neural_result['TP']} cancellations and {config['model']} caught {tree_result['TP']}. "
    f"The network would cost an extra ₹{neural_result['INR_1000']-tree_result['INR_1000']:,.2f} per 1,000 orders. "
    f"{config['model']} also ranked cancellations more accurately and its SHAP results make individual flags easier to explain.",
    "## Results on the test set",
    table(
        pd.DataFrame(rows)[
            [
                "model",
                "threshold",
                "PR_AUC",
                "recall",
                "precision",
                "TP",
                "FP",
                "INR_1000",
            ]
        ],
        digits=7,
    ),
    "Both models use the same prices, ₹120 per missed cancellation and ₹15 per false alert. XGBoost used out-of-fold predictions to set its cutoff. The network used a separate validation split. Neither used test labels to choose a threshold.",
    "## Network design",
    f"The network takes {d} inputs. Its two hidden layers have 64 and 32 units. Batch normalisation comes before each ReLU, and the final layer produces one logit. "
    "The linear layers use He initialisation. Adam updates the weights in shuffled batches of 256. Weighted binary cross-entropy gives extra weight to cancellations.",
    f"Counting weights, biases and the two scale and shift parameters per normalised unit gives ({d}+1) × 64 + (64+1) × 32 + 33 + 2 × (64+32) = **{calculated:,}**. "
    f"PyTorch counted {counted:,} trainable parameters.",
    "## When training stopped",
    "The validation split holds back 20% of training orders and preserves the cancellation rate. Both models use the same fitted preprocessor. "
    "That means validation inputs contributed to the earlier scaling statistics, although the neural network never trained on their labels. The test orders remained separate.",
    f"Validation AP peaked at {best:.4f} in epoch {best_epoch}. Training loss kept falling, but reducing the learning rate did not improve validation AP. "
    f"After eight epochs without improvement, training stopped at epoch {epoch}, before the limit of 60.",
    table(history, ["Epoch", "Training loss", "Validation AP", "Learning rate"], 7),
    f"After loading `{checkpoint}` into a new network, the largest change in validation logits was {error:.2g}. The tolerance was 0.000001.",
)
print(summary)
