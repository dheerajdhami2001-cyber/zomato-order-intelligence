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
from sklearn.base import clone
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


# Use exactly the fitted stage-two map. No labels enter its imputation or scaling.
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
report(
    "partB_neural_challenger",
    "# Neural cancellation challenger",
    f"Input width {d}. The formula ({d}+1)×64 + (64+1)×32 + 33 + 2×(64+32) gives {calculated}. "
    f"Torch counts {counted} trainable parameters. Both hidden layers use batch normalisation before ReLU. "
    "He initialisation, a single logit, class-weighted BCE, Adam and shuffled batches of 256 are used.",
    "The stratified validation split is 20% of training. The shared Stage 2 transformer already saw unlabelled validation inputs, "
    "so this comparison shares their scaling statistics. The test set remained separate.",
    table(history, ["Epoch", "Training loss", "Validation AP", "Learning rate"], 7),
    f"Best epoch {best_epoch}. Stopped at epoch {epoch} with patience 8 and a cap of 60. Reloaded maximum logit difference {error:.2g}.",
    "## Held-out comparison",
    "The network uses minimum validation cost. The earlier model uses out-of-fold cost. Both use the same INR 120/15 loss rule.",
    table(
        pd.DataFrame(rows)[
            ["model", "threshold", "PR_AUC", "recall", "precision", "INR_1000"]
        ]
    ),
    summary
    + f" The network changes cost by INR {rows[1]['INR_1000']-rows[0]['INR_1000']:+.2f} per 1,000. "
    "Keep the Stage 2 model as the release candidate because its threshold uses all training folds and its tree explanations can be inspected. "
    "Validate any proposed switch on another period before changing the confirmation policy.",
)
print(summary)
