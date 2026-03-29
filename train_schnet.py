import schnetpack as spk
import schnetpack.train as trn
from schnetpack.train.metrics import MeanAbsoluteError
from torch.utils.data import random_split
import torch
import pandas as pd
import os

db_path = "materials.db"

# -------------------------
# Load dataset
# -------------------------

dataset = spk.data.AtomsData(
    db_path,
    available_properties=["band_gap"]
)

print("Dataset size:", len(dataset))

n = len(dataset)

train_size = int(0.8 * n)
val_size = int(0.1 * n)
test_size = n - train_size - val_size

print("Split:", train_size, val_size, test_size)

train, val, test = random_split(
    dataset,
    [train_size, val_size, test_size]
)

train_loader = spk.data.AtomsLoader(
    train,
    batch_size=16,
    shuffle=True
)

val_loader = spk.data.AtomsLoader(
    val,
    batch_size=16
)

# -------------------------
# Model
# -------------------------

representation = spk.representation.SchNet(
    n_atom_basis=64,
    n_interactions=3,
    cutoff=5.0
)

output = spk.atomistic.Atomwise(
    n_in=64,
    property="band_gap"
)

model = spk.AtomisticModel(
    representation,
    output
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)

metrics = [
    MeanAbsoluteError("band_gap")
]

result_folder = "TEST_RESULTS"

if not os.path.exists(result_folder):
    os.makedirs(result_folder)

# -------------------------
# Trainer
# -------------------------

trainer = trn.Trainer(
    model_path="model",
    model=model,
    loss_fn=trn.build_mse_loss(["band_gap"]),
    optimizer=optimizer,
    train_loader=train_loader,
    validation_loader=val_loader,
    checkpoint_interval=1,
    hooks=[
        trn.CSVHook(
            log_path=result_folder,
            metrics=metrics
        )
    ]
)

print("Starting training...")

trainer.train(
    device="cpu",
    n_epochs=50
)

print("Training finished")

# -------------------------
# Keep only needed columns
# -------------------------

log_file = os.path.join(result_folder, "log.csv")

df = pd.read_csv(log_file)

print("Columns found:", df.columns)

epoch_col = None
loss_col = None
mae_col = None
time_col = None

for c in df.columns:

    name = c.lower()

    if "epoch" in name:
        epoch_col = c

    elif "loss" in name and "val" not in name:
        loss_col = c

    elif "mae" in name or "absolute" in name:
        mae_col = c

    elif "time" in name:
        time_col = c


cols = []

if epoch_col:
    cols.append(epoch_col)

if loss_col:
    cols.append(loss_col)

if mae_col:
    cols.append(mae_col)

if time_col:
    cols.append(time_col)


new_df = df[cols]

new_names = []

if epoch_col:
    new_names.append("epoch")

if loss_col:
    new_names.append("loss")

if mae_col:
    new_names.append("MAE")

if time_col:
    new_names.append("time")


new_df.columns = new_names

new_df.to_csv(log_file, index=False)

print("Final log saved")