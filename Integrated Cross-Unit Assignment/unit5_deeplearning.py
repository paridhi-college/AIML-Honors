
import time
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from PIL import Image
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from fastai.vision.all import (
    DataBlock, ImageBlock, CategoryBlock, ColReader,
    ColSplitter, vision_learner, resnet18,
    accuracy, F1Score, set_seed
)

import generate_data as cfg


warnings.filterwarnings("ignore")

FASTAI_EPOCHS = 8
TORCH_EPOCHS = 30
BATCH_SIZE = 64

SPARK_COLS = [
    "pressure_std",
    "rf_offset_W",
    "rf_std",
    "endpoint_s",
    "pm_age_days",
    "rf_drift_sigma",
    "pressure_noise_ratio",
    "ooc_samples"
]

TAB_COLS = list(cfg.CODED_NAMES) + SPARK_COLS
PATTERNS = [str(p) for p in cfg.PATTERNS]


def split_by_lot(table):
    lots = (
        table.groupby(["fab", "lot_id"], as_index=False)
        ["process_start"].min()
    )

    lots["process_start"] = pd.to_datetime(
        lots["process_start"]
    )

    lots = lots.sort_values(
        ["fab", "process_start"]
    )

    lots["rank"] = lots.groupby("fab").cumcount()

    lots["total"] = lots.groupby("fab")["lot_id"].transform("count")

    lots["is_valid"] = (
        lots["rank"] >=
        np.maximum(
            1,
            np.ceil(lots["total"] * 0.8)
        )
    )

    lots["lot_key"] = (
        lots["fab"].astype(str) + "::" +
        lots["lot_id"].astype(str)
    )

    valid_keys = lots.loc[
        lots["is_valid"], "lot_key"
    ]

    table_keys = (
        table["fab"].astype(str) + "::" +
        table["lot_id"].astype(str)
    )

    valid = table_keys.isin(valid_keys).to_numpy()

    if valid.sum() == 0 or valid.sum() == len(table):
        order = lots.sort_values(
            ["process_start", "fab"]
        )

        n_valid = max(1, int(np.ceil(len(order) * 0.2)))

        valid_keys = set(
            order.tail(n_valid)["lot_key"]
        )

        valid = table_keys.isin(valid_keys).to_numpy()

    if valid.sum() == 0 or valid.sum() == len(table):
        raise ValueError("Unable to create valid train/validation split.")

    return valid


def maps_to_tensor(maps):
    maps = torch.as_tensor(
        maps.astype(np.int64),
        dtype=torch.long
    )

    pass_map = maps == 1
    fail_map = maps > 1
    wafer_map = maps > 0

    return torch.stack(
        [pass_map, fail_map, wafer_map],
        dim=1
    ).float()


def write_pngs(maps, folder):
    folder.mkdir(parents=True, exist_ok=True)

    paths = []

    for i, wafer in enumerate(maps):
        image = np.zeros(
            wafer.shape + (3,),
            dtype=np.uint8
        )

        image[wafer == 1] = (40, 170, 90)
        image[wafer > 1] = (220, 50, 40)
        image[wafer == 0] = (235, 235, 235)

        img = Image.fromarray(image).resize(
            (64, 64),
            Image.Resampling.NEAREST
        )

        path = folder / f"wafer_{i}.png"
        img.save(path)
        paths.append(str(path))

    return paths


def train_fastai(df):
    set_seed(cfg.SEED)

    data = DataBlock(
        blocks=(
            ImageBlock,
            CategoryBlock(vocab=PATTERNS)
        ),
        get_x=ColReader("png"),
        get_y=ColReader("pattern_label"),
        splitter=ColSplitter("is_valid")
    )

    dls = data.dataloaders(
        df,
        bs=BATCH_SIZE,
        num_workers=0
    )

    learner = vision_learner(
        dls,
        resnet18,
        pretrained=False,
        metrics=[
            accuracy,
            F1Score(average="macro")
        ]
    )

    start = time.perf_counter()

    learner.fit_one_cycle(
        FASTAI_EPOCHS,
        0.003
    )

    seconds = time.perf_counter() - start

    predictions, actual = learner.get_preds(
        dl=dls.valid
    )

    classes = np.asarray(dls.vocab)

    history = pd.DataFrame(
        learner.recorder.values,
        columns=[
            "train_loss",
            "valid_loss",
            "accuracy",
            "f1_macro"
        ]
    )

    return {
        "model": learner,
        "history": history,
        "y_true": classes[actual.numpy()],
        "y_pred": classes[predictions.argmax(1).numpy()],
        "seconds": seconds,
        "n_params": sum(
            p.numel() for p in learner.model.parameters()
        )
    }


class FusionNet(nn.Module):

    def __init__(self, n_numbers, n_classes):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        self.mlp = nn.Sequential(
            nn.Linear(n_numbers, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes)
        )

    def forward(self, image, numbers):
        image_features = self.cnn(image)
        number_features = self.mlp(numbers)

        combined = torch.cat(
            [image_features, number_features],
            dim=1
        )

        return self.fc(combined)


def train_fusion(x_img, x_num, y, is_valid):
    torch.manual_seed(cfg.SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train = ~is_valid
    valid = is_valid

    if train.sum() == 0 or valid.sum() == 0:
        raise ValueError("Training or validation set is empty.")

    mean = np.nanmean(x_num[train], axis=0)
    mean = np.nan_to_num(mean, nan=0.0)

    x_num = np.where(
        np.isfinite(x_num),
        x_num,
        mean
    )

    std = x_num[train].std(axis=0)
    std[std < 1e-6] = 1.0

    x_num = torch.tensor(
        (x_num - mean) / std,
        dtype=torch.float32
    )

    y = torch.tensor(y, dtype=torch.long)

    x_img = x_img.to(device)
    x_num = x_num.to(device)
    y = y.to(device)

    model = FusionNet(
        x_num.shape[1],
        len(PATTERNS)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.002
    )

    train_indices = np.where(train)[0]
    valid_indices = np.where(valid)[0]

    history = []
    start = time.perf_counter()

    for epoch in range(TORCH_EPOCHS):
        model.train()

        np.random.shuffle(train_indices)
        total_loss = 0.0

        for i in range(0, len(train_indices), BATCH_SIZE):
            batch = train_indices[i:i+BATCH_SIZE]

            optimizer.zero_grad()

            output = model(
                x_img[batch],
                x_num[batch]
            )

            loss = loss_fn(output, y[batch])

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()

        with torch.no_grad():
            output = model(
                x_img[valid_indices],
                x_num[valid_indices]
            )

            valid_loss = loss_fn(
                output,
                y[valid_indices]
            ).item()

            predictions = output.argmax(1).cpu().numpy()

            actual = y[valid_indices].cpu().numpy()

        history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss,
            "valid_loss": valid_loss,
            "accuracy": accuracy_score(actual, predictions),
            "f1_macro": f1_score(
                actual,
                predictions,
                average="macro",
                zero_division=0
            )
        })

    seconds = time.perf_counter() - start

    return {
        "model": model,
        "history": pd.DataFrame(history),
        "y_true": np.asarray(PATTERNS)[actual],
        "y_pred": np.asarray(PATTERNS)[predictions],
        "seconds": seconds,
        "n_params": sum(
            p.numel() for p in model.parameters()
        ),
        "mean": mean,
        "std": std,
        "device": str(device)
    }


def summarise(name, result):
    return {
        "model": name,
        "accuracy": accuracy_score(
            result["y_true"],
            result["y_pred"]
        ),
        "f1_score": f1_score(
            result["y_true"],
            result["y_pred"],
            average="macro",
            zero_division=0
        ),
        "parameters": result["n_params"],
        "training_time": round(result["seconds"], 2)
    }


def plot_results(results, path):
    fig, axes = plt.subplots(
        1, len(results) + 1,
        figsize=(6 * (len(results) + 1), 5)
    )

    for name, result in results.items():
        history = result["history"]

        axes[0].plot(
            history["f1_macro"].to_numpy(),
            label=name
        )

    axes[0].set_title("Validation F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Macro F1")
    axes[0].legend()

    for ax, (name, result) in zip(
        axes[1:],
        results.items()
    ):
        cm = confusion_matrix(
            result["y_true"],
            result["y_pred"],
            labels=PATTERNS
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=PATTERNS,
            yticklabels=PATTERNS,
            ax=ax
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(path, dpi=250)
    plt.close()


def prepare_numeric_data(df, is_valid):
    columns = []

    for col in TAB_COLS:
        if col not in df.columns:
            df[col] = np.nan

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        columns.append(col)

    for chamber in cfg.CHAMBERS:
        name = f"chamber_{chamber}"

        df[name] = (
            df["chamber"].astype(str) == str(chamber)
        ).astype(float)

        columns.append(name)

    x_num = df[columns].to_numpy(dtype=np.float64)

    train = ~is_valid

    medians = np.nanmedian(
        x_num[train],
        axis=0
    )

    medians = np.nan_to_num(
        medians,
        nan=0.0
    )

    missing = ~np.isfinite(x_num)
    x_num[missing] = np.broadcast_to(
        medians,
        x_num.shape
    )[missing]

    return x_num, columns


def main():
    cfg.make_folders()

    table = pd.read_csv(
        cfg.PROCESSED / "wafer_table.csv",
        parse_dates=["process_start"]
    )

    maps = np.load(
        cfg.PROCESSED / "maps.npy"
    )

    if len(table) != len(maps):
        raise ValueError(
            "Wafer table and wafer maps have different lengths."
        )

    if table["wafer_id"].duplicated().any():
        raise ValueError("Duplicate wafer IDs in wafer_table.csv.")

    spark_path = cfg.PROCESSED / "spark_features.csv"

    if not spark_path.exists():
        raise FileNotFoundError(
            "Run spark_pipeline.py before deeplearning.py."
        )

    spark = pd.read_csv(spark_path)

    if spark["wafer_id"].duplicated().any():
        raise ValueError(
            "Spark features must contain one row per wafer."
        )

    table["wafer_id"] = table["wafer_id"].astype(str)
    spark["wafer_id"] = spark["wafer_id"].astype(str)

    table["pattern_label"] = (
        table["pattern_label"].astype(str)
    )

    df = table.merge(
        spark,
        on="wafer_id",
        how="inner",
        validate="one_to_one"
    )

    if df.empty:
        raise ValueError("No matching wafer records found.")

    map_lookup = {
        wafer_id: i
        for i, wafer_id in enumerate(table["wafer_id"])
    }

    map_indices = np.array([
        map_lookup[wafer_id]
        for wafer_id in df["wafer_id"]
    ])

    maps = maps[map_indices]

    df = df.reset_index(drop=True)

    unknown = set(df["pattern_label"]) - set(PATTERNS)

    if unknown:
        raise ValueError(
            f"Unknown pattern labels: {sorted(unknown)}"
        )

    is_valid = split_by_lot(df)

    df["is_valid"] = is_valid

    print("Total wafers:", len(df))
    print("Training wafers:", (~is_valid).sum())
    print("Validation wafers:", is_valid.sum())

    if set(df.loc[~is_valid, "pattern_label"]) != set(PATTERNS):
        raise ValueError(
            "Training data does not contain every configured pattern."
        )

    df["png"] = write_pngs(
        maps,
        cfg.PROCESSED / "wafer_png"
    )

    print("\nTraining FastAI vision learner...")

    fastai_result = train_fastai(
        df[["png", "pattern_label", "is_valid"]].copy()
    )

    fastai_result["model"].export(
        cfg.MODELS / "wafer_vision_learner.pkl"
    )

    results = {
        "fastai_resnet18": fastai_result
    }

    print("\nTraining PyTorch fusion classifier...")

    x_img = maps_to_tensor(maps)

    x_num, number_columns = prepare_numeric_data(
        df.copy(),
        is_valid
    )

    label_map = {
        pattern: i
        for i, pattern in enumerate(PATTERNS)
    }

    y = df["pattern_label"].map(
        label_map
    ).to_numpy(dtype=np.int64)

    fusion_result = train_fusion(
        x_img,
        x_num,
        y,
        is_valid
    )

    results["pytorch_fusion"] = fusion_result

    torch.save(
        {
            "state_dict": fusion_result["model"].state_dict(),
            "number_columns": number_columns,
            "mean": fusion_result["mean"],
            "std": fusion_result["std"],
            "classes": PATTERNS
        },
        cfg.MODELS / "wafer_fusion_net.pt"
    )

    result_table = pd.DataFrame([
        summarise(name, result)
        for name, result in results.items()
    ])

    result_table.round(4).to_csv(
        cfg.RES / "dl_results.csv",
        index=False
    )

    plot_results(
        results,
        cfg.FIG / "05_deep_learning.png"
    )

    print("\nModel comparison:")
    print(result_table.round(4).to_string(index=False))

    cfg.save_summary(
        "unit5_deeplearning",
        result_table.round(4).to_dict("records")
    )

    print("\nDeep learning completed successfully.")


if __name__ == "__main__":
    main()
