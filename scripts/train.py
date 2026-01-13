import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
import yaml
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from src.data import load_dataset
from src.features import build_numeric_preprocess
from src.model import build_model

def load_cfg(path="config/train.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_confusion_matrix(y_true, y_pred, out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Pred")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    cfg = load_cfg()
    art_dir = Path(cfg.get("artifacts_dir") or cfg.get("model", {}).get("artifacts_dir") or "artifacts")
    art_dir.mkdir(exist_ok=True, parents=True)

    X, y = load_dataset(cfg)
    split_cfg = cfg.get("split") or cfg.get("data", {}).get("split") or {}
    test_size = float(split_cfg.get("test_size", 0.2))
    random_state = split_cfg.get("random_state")
    if random_state is not None:
        random_state = int(random_state)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    preprocess = build_numeric_preprocess()
    model = build_model(cfg)
    
    pipe = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model),
    ])
    
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    
    acc = float(accuracy_score(yte, pred))
    f1 = float(f1_score(yte, pred, average="macro"))
    
    joblib.dump(pipe, art_dir / "model.joblib")
    with open(art_dir / "metrics.json", "w") as f:
        json.dump({"accuracy": acc, "f1_macro": f1}, f, indent=2)
        
    save_confusion_matrix(yte, pred, art_dir / "confusion_matrix.png")
    print("Train OK:", {"accuracy": acc, "f1_macro": f1})

if __name__ == "__main__":
    main()

