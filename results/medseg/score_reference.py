"""Score xTinyU-Net's saved test predictions with medseg.metrics, so both models share one metric code.

Usage, from the Jeveration root: .venv/bin/python results/medseg/score_reference.py
Writes results/medseg/reference/<dataset>/metrics.csv.
"""
from pathlib import Path

from medseg.metrics import score_folder

ROOT = Path(__file__).resolve().parents[2]
XTINY = ROOT.parent / "xtinyunet/data/nnUNet_results/nnunet"
REFERENCE = {
    "busbra": "Dataset301_busbra/nnUNetTrainer__nnUNetPlans__2d_tiny8",
    "echonet": "Dataset302_EchoNet-Dynamic/nnUNetTrainer__nnUNetPlans__2d_tiny8",
    "isic2018": "Dataset300_isic2018/nnUNetTrainer__nnUNetPlans__2d_tiny8",
    "fives": "Dataset309_FIVES/nnUNetTrainer__nnUNetPlans__2d_xtiny8",
}

if __name__ == "__main__":
    for name, folder in REFERENCE.items():
        ds = folder.split("/")[0]
        out = Path(__file__).parent / "reference" / name
        out.mkdir(parents=True, exist_ok=True)
        rows = score_folder(XTINY / folder / "fold_0/test" / ds / "preds", ROOT / "data" / name / "labelsTs", 2,
                            out / "metrics.csv")
        print(name, len(rows), flush=True)
