"""Score the reference models' saved test predictions with medseg.metrics, so every model shares one metric code.

Usage, from the Jeveration root: .venv/bin/python results/medseg/score_reference.py
Writes results/medseg/reference/<model>/<dataset>/metrics.csv.
"""
from pathlib import Path

from medseg.metrics import score_folder

ROOT = Path(__file__).resolve().parents[2]
NNUNET = ROOT.parent / "xtinyunet/data/nnUNet_results/nnunet"
FOLDS = {
    "xtiny": {
        "busbra": "Dataset301_busbra/nnUNetTrainer__nnUNetPlans__2d_tiny8",
        "echonet": "Dataset302_EchoNet-Dynamic/nnUNetTrainer__nnUNetPlans__2d_tiny8",
        "isic2018": "Dataset300_isic2018/nnUNetTrainer__nnUNetPlans__2d_tiny8",
        "fives": "Dataset309_FIVES/nnUNetTrainer__nnUNetPlans__2d_xtiny8",
    },
    "nnunet": {
        "busbra": "Dataset301_busbra/nnUNetTrainer_100epochs__nnUNetPlans__2d",
        "echonet": "Dataset302_EchoNet-Dynamic/nnUNetTrainer_100epochs__nnUNetPlans__2d",
        "isic2018": "Dataset300_isic2018/nnUNetTrainer_100epochs__nnUNetPlans__2d",
        "fives": "Dataset309_FIVES/nnUNetTrainer_100epochs__nnUNetPlans__2d",
    },
}


def preds(model, name):
    folder = FOLDS[model][name]
    return NNUNET / folder / "fold_0/test" / folder.split("/")[0] / "preds"


if __name__ == "__main__":
    for model, folds in FOLDS.items():
        for name in folds:
            out = Path(__file__).parent / "reference" / model / name
            if (out / "metrics.csv").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            rows = score_folder(preds(model, name), ROOT / "data" / name / "labelsTs", 2, out / "metrics.csv")
            print(model, name, len(rows), flush=True)
