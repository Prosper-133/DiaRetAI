import csv
import io
import os
import re
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NEEDS_REVIEW_FOLDER = "Needs Review"

DEFAULT_CKPT_NAME = "resnet50_dr_combined.pt"
DEFAULT_CKPT_URL = (
    "https://github.com/Prosper-133/DiaRetAI/releases/download/"
    "v0.1.0-Combined-weights/resnet50_dr_combined.pt"
)

DEFAULT_IDX_TO_LABEL = {
    0: "Healthy Patients",
    1: "Mild Diabetic Retinopathy Patients",
    2: "Moderate Diabetic Retinopathy Patients",
    3: "Severe Diabetic Retinopathy Patients",
    4: "Proliferative Diabetic Retinopathy Patients",
}

SHORT_STAGE_LABELS = ["0", "1", "2", "3", "4"]

ALIAS_TO_IDX = {
    "0": 0, "00_no_dr": 0, "no_dr": 0, "healthy": 0, "healthy_patients": 0, "healthy patients": 0,
    "1": 1, "01_mild_npdr": 1, "mild": 1, "mild_npdr": 1, "mild_diabetic_retinopathy_patients": 1, "mild diabetic retinopathy patients": 1,
    "2": 2, "02_moderate_npdr": 2, "moderate": 2, "moderate_npdr": 2, "moderate_diabetic_retinopathy_patients": 2, "moderate diabetic retinopathy patients": 2,
    "3": 3, "03_severe_npdr": 3, "severe": 3, "severe_npdr": 3, "severe_diabetic_retinopathy_patients": 3, "severe diabetic retinopathy patients": 3,
    "4": 4, "04_proliferative_dr": 4, "proliferative": 4, "proliferative_dr": 4, "proliferative_diabetic_retinopathy_patients": 4, "proliferative diabetic retinopathy patients": 4,
}

st.set_page_config(
    page_title="DiaRetAI",
    page_icon="👁️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, rgba(0, 180, 255, 0.08), transparent 35%);
        }
        .guide-box {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 14px 16px;
            margin: 10px 0 18px 0;
            background: rgba(15, 23, 42, 0.42);
            font-size: 0.94rem;
            line-height: 1.55;
        }
        .folder-card {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 4px solid #00b4ff;
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
            background: rgba(15, 23, 42, 0.45);
        }
        .review-card {
            border-left-color: #f59e0b;
        }
        .folder-title {
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 4px;
            word-break: break-word;
        }
        .subtle {
            color: #94a3b8;
            font-size: 0.85rem;
        }
        .legend-note {
            color: #94a3b8;
            font-size: 0.8rem;
            margin-top: 4px;
        }
        [data-testid="stMetric"] {
            padding: 8px 10px;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.35);
            border: 1px solid rgba(148, 163, 184, 0.14);
        }
        [data-testid="stImage"] img,
        [data-testid="stPyplotChart"] > div {
            max-width: 100%;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.1rem;
                padding-left: 0.8rem;
                padding-right: 0.8rem;
                padding-bottom: 2.5rem;
            }
            h1 {
                font-size: 1.65rem !important;
            }
            h2, h3, .stSubheader {
                font-size: 1.15rem !important;
            }
            .guide-box {
                padding: 11px 12px;
                font-size: 0.88rem;
                line-height: 1.45;
            }
            .folder-card {
                padding: 10px 12px;
            }
            [data-testid="stMetricValue"] {
                font-size: 1.2rem !important;
            }
            .stButton > button,
            .stDownloadButton > button {
                min-height: 44px;
                font-size: 0.92rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_ckpt_url() -> str:
    try:
        if "DIARETAI_CKPT_URL" in st.secrets:
            val = str(st.secrets["DIARETAI_CKPT_URL"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv("DIARETAI_CKPT_URL", DEFAULT_CKPT_URL).strip()


def resolve_checkpoint_path(ckpt_input_str: str) -> Path:
    raw = (ckpt_input_str or "").strip() or DEFAULT_CKPT_NAME
    ckpt_path = Path(raw)
    if not ckpt_path.is_absolute():
        if os.getenv("STREAMLIT_SERVER_HEADLESS") or Path("/mount/src").exists():
            ckpt_path = Path("/tmp") / ckpt_path.name
        else:
            ckpt_path = Path(__file__).resolve().parent / ckpt_path
    return ckpt_path


@st.cache_resource
def ensure_checkpoint_downloaded(ckpt_path_str: str, ckpt_url: str) -> tuple[bool, str]:
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists() and ckpt_path.stat().st_size > 0:
        return True, f"Using cached checkpoint at {ckpt_path}"

    if not ckpt_url:
        return False, f"Checkpoint not found at {ckpt_path} and DIARETAI_CKPT_URL is empty."

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".part")

    try:
        req = urllib.request.Request(
            ckpt_url,
            headers={"User-Agent": "DiaRetAI-Streamlit-Loader/1.0"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

        if tmp_path.stat().st_size < 1_000_000:
            tmp_path.unlink(missing_ok=True)
            return False, "Downloaded file was too small; check that DIARETAI_CKPT_URL is a direct release asset."

        tmp_path.replace(ckpt_path)
        return True, f"Downloaded checkpoint to {ckpt_path}"
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return False, f"Checkpoint download failed: {exc}"


def build_model(num_classes: int, dropout_p: float, device: torch.device) -> nn.Module:
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model.to(device)


@st.cache_resource
def load_predictor(ckpt_path_str: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path_str, map_location=device)

    if isinstance(ckpt, dict):
        num_classes = ckpt.get("num_classes", 5)
        img_size = ckpt.get("img_size", (224, 336))
        dropout_p = ckpt.get("dropout_p", 0.2)
        norm = ckpt.get(
            "normalization",
            {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        )
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    else:
        num_classes = 5
        img_size = (224, 336)
        dropout_p = 0.2
        norm = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
        state_dict = ckpt

    if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict):
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

    if isinstance(state_dict, dict):
        if "fc.weight" in state_dict and "fc.1.weight" not in state_dict:
            state_dict["fc.1.weight"] = state_dict.pop("fc.weight")
        if "fc.bias" in state_dict and "fc.1.bias" not in state_dict:
            state_dict["fc.1.bias"] = state_dict.pop("fc.bias")

    model = build_model(num_classes=num_classes, dropout_p=dropout_p, device=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm["mean"], std=norm["std"]),
    ])
    return model, preprocess, DEFAULT_IDX_TO_LABEL, num_classes, device


def read_gt_csv(uploaded_csv) -> pd.DataFrame:
    uploaded_csv.seek(0)
    raw_bytes = uploaded_csv.read()
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text), sep=None, engine="python")


def extract_idrid_key(name: str) -> str | None:
    match = re.search(r"(idrid_\d+)", name.lower())
    return match.group(1) if match else None


def normalize_label_to_idx(val) -> int | None:
    if pd.isna(val):
        return None
    raw = str(val).strip().lower()
    if raw in ALIAS_TO_IDX:
        return ALIAS_TO_IDX[raw]
    s = raw.replace("-", "_").replace(" ", "_")
    if s in ALIAS_TO_IDX:
        return ALIAS_TO_IDX[s]
    if s.startswith("class_") and s.removeprefix("class_") in ALIAS_TO_IDX:
        return ALIAS_TO_IDX[s.removeprefix("class_")]
    if s.startswith("dr") and s.removeprefix("dr") in {"0", "1", "2", "3", "4"}:
        return int(s.removeprefix("dr"))
    try:
        idx = int(float(s))
        return idx if 0 <= idx < 5 else None
    except ValueError:
        return None


def match_ground_truth_to_records(records: list[dict], gt_df: pd.DataFrame, stage_names: list[str]):
    file_cols = ["filename", "image", "image name", "image_name", "file", "img_name", "id_code"]
    label_cols = [
        "label", "dr_class", "retinopathy grade", "retinopathy_grade",
        "stage", "ground_truth", "diagnosis", "true_label",
    ]

    cols_lower = {str(c).strip().lower(): c for c in gt_df.columns}
    file_col = next((cols_lower[c] for c in file_cols if c in cols_lower), gt_df.columns[0])
    label_col = next(
        (cols_lower[c] for c in label_cols if c in cols_lower),
        gt_df.columns[1] if len(gt_df.columns) > 1 else None,
    )
    if label_col is None:
        return [], "Ground truth CSV needs at least two columns (filename and label).", [], {}

    gt_map = {}
    parsed_rows = 0
    for _, row in gt_df.iterrows():
        raw_val = row[file_col]
        if pd.isna(raw_val):
            continue
        cleaned = str(raw_val).strip().strip('"').strip("'")
        raw_name = Path(cleaned).name
        if not raw_name:
            continue
        stem = Path(raw_name).stem.lower()
        idx = normalize_label_to_idx(row[label_col])
        if idx is not None:
            gt_map[raw_name.lower()] = idx
            gt_map[stem] = idx
            id_key = extract_idrid_key(stem)
            if id_key:
                gt_map[id_key] = idx
            parsed_rows += 1

    annotated = []
    matched_total = 0
    unmatched_files = []
    for r in records:
        fname = r["filename"].lower()
        stem = Path(fname).stem
        id_key = extract_idrid_key(stem)
        true_idx = gt_map.get(fname)
        if true_idx is None:
            true_idx = gt_map.get(stem)
        if true_idx is None and id_key:
            true_idx = gt_map.get(id_key)

        if true_idx is not None:
            true_stage = stage_names[true_idx]
            status = "correct" if true_idx == r["pred_idx"] else "wrong"
            matched_total += 1
        else:
            true_stage = ""
            status = "unmatched"
            unmatched_files.append(r["filename"])

        annotated.append({
            **r,
            "true_idx": true_idx,
            "true_stage": true_stage,
            "ground_truth": status,
        })

    debug_info = {
        "file_col": file_col,
        "label_col": label_col,
        "parsed_rows": parsed_rows,
        "matched_total": matched_total,
        "sample_csv_keys": list(gt_map.keys())[:5],
        "sample_img_names": [r["filename"] for r in records[:5]],
    }

    err = None
    if matched_total == 0:
        err = (
            f"No filenames matched between the uploaded images and the ground truth CSV "
            f"(checked columns '{file_col}' and '{label_col}', parsed {parsed_rows} valid label rows)."
        )
    return annotated, err, unmatched_files, debug_info


def compute_evaluation(annotated_records: list[dict], stage_names: list[str]):
    matched = [r for r in annotated_records if r.get("true_idx") is not None]
    if not matched:
        return None, "No filenames matched between the sorted images and the ground truth CSV."

    num_classes = len(stage_names)
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    correct = 0
    for m in matched:
        t = m["true_idx"]
        p = m["pred_idx"]
        cm[t][p] += 1
        if t == p:
            correct += 1

    accuracy = correct / len(matched)

    per_class = []
    f1_scores = []
    for i, name in enumerate(stage_names):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(num_classes)) - tp
        fn = sum(cm[i][c] for c in range(num_classes)) - tp
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        if support > 0:
            f1_scores.append(f1)
        per_class.append({
            "Stage": name,
            "Support": support,
            "Precision": round(precision * 100, 1),
            "Recall": round(recall * 100, 1),
            "F1 (%)": round(f1 * 100, 1),
        })

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    review_errors = sum(1 for m in matched if m["needs_review"] and m["true_idx"] != m["pred_idx"])

    cm_df = pd.DataFrame(
        cm,
        index=[f"True: {n}" for n in stage_names],
        columns=[f"Pred: {n}" for n in stage_names],
    )

    return {
        "matched_count": len(matched),
        "correct_count": correct,
        "total_sorted": len(annotated_records),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "review_errors_caught": review_errors,
        "per_class_df": pd.DataFrame(per_class),
        "cm_df": cm_df,
    }, None


def compute_scoped_evaluation(annotated_records: list[dict], stage_names: list[str], scope: str):
    if scope == "Confident only (excludes Needs Review)":
        scoped = [r for r in annotated_records if not r["needs_review"]]
    else:
        scoped = annotated_records
    return compute_evaluation(scoped, stage_names)


def plot_confusion_matrix(cm_df: pd.DataFrame):
    matrix = cm_df.to_numpy(dtype=int)
    n_rows, n_cols = matrix.shape
    labels = SHORT_STAGE_LABELS[:n_rows] if n_rows == len(SHORT_STAGE_LABELS) else [str(i) for i in range(n_rows)]

    fig, ax = plt.subplots(figsize=(4.6, 3.5), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=7.5)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(labels, color="#e2e8f0", fontsize=8.5)
    ax.set_yticklabels(labels, color="#e2e8f0", fontsize=8.5)

    ax.set_xlabel("Predicted", color="#f8fafc", fontsize=9, fontweight="bold", labelpad=5)
    ax.set_ylabel("True", color="#f8fafc", fontsize=9, fontweight="bold", labelpad=5)
    ax.set_title("Confusion Matrix", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)

    thresh = matrix.max() / 2.0 if matrix.size and matrix.max() > 0 else 0.0
    for r in range(n_rows):
        for c in range(n_cols):
            val = matrix[r, c]
            color = "#0f172a" if val > thresh else "#f8fafc"
            ax.text(c, r, f"{val}", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#1e293b", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    fig.tight_layout(pad=0.6)
    return fig


def write_predictions_summary_csv(
    summary_csv: Path,
    records: list[dict],
    stage_names: list[str],
    has_ground_truth: bool,
    eval_res: dict | None = None,
):
    if not records:
        return

    gt_cols = ["ground_truth_stage", "ground_truth"] if has_ground_truth else []
    fieldnames = [
        "filename",
        "destination_folder",
        "predicted_stage",
        "confidence",
        "needs_review",
        *gt_cols,
        "output_path",
        *stage_names,
    ]

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            out_r = {
                "filename": r["filename"],
                "destination_folder": r["destination_folder"],
                "predicted_stage": r["predicted_stage"],
                "confidence": round(r["confidence"], 4),
                "needs_review": r["needs_review"],
                "output_path": r["output_path"],
            }
            if has_ground_truth:
                out_r["ground_truth_stage"] = r.get("true_stage", "")
                out_r["ground_truth"] = r.get("ground_truth", "unmatched")
            for s in stage_names:
                out_r[s] = round(r[s], 4)
            writer.writerow(out_r)

        if has_ground_truth and eval_res is not None:
            correct_pct = round(eval_res["accuracy"] * 100, 1)
            writer.writerow({
                "filename": "Correct Predictions (%)",
                "destination_folder": f"{correct_pct}%",
                "predicted_stage": f"{eval_res['correct_count']}/{eval_res['matched_count']}",
            })

            writer.writerow({})
            writer.writerow({"filename": "EVALUATION METRICS"})
            writer.writerow({"filename": "Matched Images", "destination_folder": f"{eval_res['matched_count']}/{eval_res['total_sorted']}"})
            writer.writerow({"filename": "Accuracy (%)", "destination_folder": correct_pct})
            writer.writerow({"filename": "Macro F1 (%)", "destination_folder": round(eval_res["macro_f1"] * 100, 1)})
            writer.writerow({"filename": "Errors Caught in Review", "destination_folder": eval_res["review_errors_caught"]})

            writer.writerow({})
            writer.writerow({"filename": "PER-CLASS METRICS"})
            per_class_rows = eval_res["per_class_df"].to_dict(orient="records")
            if per_class_rows:
                pc_writer = csv.DictWriter(f, fieldnames=["Stage", "Support", "Precision", "Recall", "F1 (%)"])
                pc_writer.writeheader()
                pc_writer.writerows(per_class_rows)

            writer.writerow({})
            writer.writerow({"filename": "CONFUSION MATRIX (Rows = True, Columns = Predicted)"})
            cm_df = eval_res["cm_df"]
            cm_writer = csv.writer(f)
            cm_writer.writerow(["True \\ Pred", *list(cm_df.columns)])
            for idx_label, row_vals in zip(cm_df.index, cm_df.values):
                cm_writer.writerow([idx_label, *row_vals.tolist()])


def build_export_zip(output_dir: Path, eval_res: dict | None = None) -> bytes:
    """Package sorted folders, CSV logs, and optional evaluation CSVs into an in-memory ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(output_dir)
                zf.write(file_path, arcname=arcname)
        if eval_res is not None:
            zf.writestr(
                "evaluation_per_class.csv",
                eval_res["per_class_df"].to_csv(index=False),
            )
            zf.writestr(
                "evaluation_confusion_matrix.csv",
                eval_res["cm_df"].to_csv(index=True),
            )
    buf.seek(0)
    return buf.getvalue()


@torch.inference_mode()
def run_sorting(
    items: list[tuple[str, bytes]],
    output_dir: Path,
    ckpt_path: Path,
    low_conf_threshold: float,
):
    model, preprocess, idx_to_label, num_classes, device = load_predictor(str(ckpt_path))

    stage_names = [idx_to_label[i] for i in range(num_classes)]
    for folder_name in stage_names + [NEEDS_REVIEW_FOLDER]:
        (output_dir / folder_name).mkdir(parents=True, exist_ok=True)

    records = []
    skipped = []

    progress_bar = st.progress(0, text="Preparing images...")
    total = max(len(items), 1)

    for idx, (filename, data) in enumerate(items, start=1):
        try:
            with Image.open(io.BytesIO(data)) as img:
                rgb = img.convert("RGB")
                tensor = preprocess(rgb).unsqueeze(0).to(device)
        except Exception as exc:
            skipped.append({"filename": filename, "reason": str(exc)})
            progress_bar.progress(idx / total, text=f"Skipped {filename}")
            continue

        logits = model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        pred_idx = int(torch.tensor(probs).argmax().item())
        predicted_stage = idx_to_label[pred_idx]
        conf = float(probs[pred_idx])
        needs_review = conf < low_conf_threshold

        destination_folder = NEEDS_REVIEW_FOLDER if needs_review else predicted_stage
        dest_path = output_dir / destination_folder / filename
        dest_path.write_bytes(data)

        row = {
            "filename": filename,
            "destination_folder": destination_folder,
            "pred_idx": pred_idx,
            "predicted_stage": predicted_stage,
            "confidence": conf,
            "needs_review": needs_review,
            "output_path": str(dest_path),
        }
        for i in range(num_classes):
            row[idx_to_label[i]] = float(probs[i])
        records.append(row)

        progress_bar.progress(idx / total, text=f"Classified {idx}/{total}: {filename}")

    folder_stats = []
    for folder_name in stage_names + [NEEDS_REVIEW_FOLDER]:
        folder_rows = [r for r in records if r["destination_folder"] == folder_name]
        count = len(folder_rows)
        if count > 0:
            confs = [r["confidence"] for r in folder_rows]
            mean_conf = sum(confs) / count
            min_conf = min(confs)
        else:
            mean_conf = 0.0
            min_conf = 0.0

        folder_stats.append({
            "folder": folder_name,
            "is_review": folder_name == NEEDS_REVIEW_FOLDER,
            "count": count,
            "mean_confidence": mean_conf,
            "min_confidence": min_conf,
        })

    summary_csv = output_dir / "predictions_summary.csv"
    write_predictions_summary_csv(
        summary_csv=summary_csv,
        records=records,
        stage_names=stage_names,
        has_ground_truth=False,
    )

    folder_csv = output_dir / "folder_confidence.csv"
    with open(folder_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["folder", "count", "mean_confidence", "min_confidence"],
        )
        writer.writeheader()
        for fs in folder_stats:
            writer.writerow({
                "folder": fs["folder"],
                "count": fs["count"],
                "mean_confidence": round(fs["mean_confidence"], 4),
                "min_confidence": round(fs["min_confidence"], 4),
            })

    return records, folder_stats, skipped, summary_csv, folder_csv, idx_to_label


st.title("DiaRetAI")
st.markdown(
    """
    <div class="guide-box">
        Drop a single fundus scan or a whole clinic folder into DiaRetAI.
        It sorts confident scans into diabetic retinopathy patient-stage folders.
        Uncertain scans go to "Needs Review" for your personal review.
    </div>
    """,
    unsafe_allow_html=True,
)

folder_options = ["All folders", NEEDS_REVIEW_FOLDER, *DEFAULT_IDX_TO_LABEL.values()]

with st.sidebar:
    st.header("Configuration")
    default_ckpt_val = os.getenv("DIARETAI_CKPT", DEFAULT_CKPT_NAME)
    ckpt_input = st.text_input("Model bundle (.pt)", value=default_ckpt_val)
    output_input = st.text_input("Output folder", value="sorted_patient_folders")
    review_threshold_pct = st.slider(
        "Needs Review threshold (%)",
        min_value=40,
        max_value=90,
        value=65,
        step=5,
    )
    table_folder_filter = st.selectbox(
        "Show only folder in table",
        options=folder_options,
        index=0,
        key="table_folder_filter",
    )

    st.divider()
    st.subheader("Ground Truth (Data Scientist Evaluation)")
    gt_file = st.file_uploader("Upload ground truth CSV", type=["csv"])
    if gt_file is not None:
        try:
            preview_gt = read_gt_csv(gt_file)
            st.caption(f"Loaded {len(preview_gt)} rows | Columns: {', '.join(map(str, preview_gt.columns))}")
        except Exception as exc:
            st.caption(f"Could not preview CSV: {exc}")

source_mode = st.radio(
    "Upload mode",
    ["Upload folder from device", "Upload single image"],
    horizontal=True,
)

uploaded_files = None
single_file = None

if source_mode == "Upload folder from device":
    uploaded_files = st.file_uploader(
        "Click to select a folder of fundus images",
        type=[ext.lstrip(".") for ext in sorted(IMAGE_EXTENSIONS)],
        accept_multiple_files="directory",
    )
else:
    single_file = st.file_uploader(
        "Click to select one fundus image",
        type=[ext.lstrip(".") for ext in sorted(IMAGE_EXTENSIONS)],
        accept_multiple_files=False,
    )

run_clicked = st.button("Classify and Sort", type="primary", use_container_width=True)

if run_clicked:
    output_dir = Path(output_input.strip() or "sorted_patient_folders")
    ckpt_path = resolve_checkpoint_path(ckpt_input)
    ckpt_url = _get_ckpt_url()

    if not ckpt_path.exists():
        with st.spinner(f"Downloading {ckpt_path.name} (~90 MB) from release..."):
            ok, status_msg = ensure_checkpoint_downloaded(str(ckpt_path), ckpt_url)
        if not ok:
            st.error(status_msg)
            st.stop()

    items: list[tuple[str, bytes]] = []
    valid_source = True

    if source_mode == "Upload folder from device":
        if not uploaded_files:
            st.error("Please select a folder containing images from your device first.")
            valid_source = False
        else:
            for uf in sorted(uploaded_files, key=lambda f: Path(f.name).name.lower()):
                clean_name = Path(uf.name).name
                if Path(clean_name).suffix.lower() in IMAGE_EXTENSIONS:
                    items.append((clean_name, uf.getvalue()))
    else:
        if single_file is None:
            st.error("Please select one fundus image first.")
            valid_source = False
        else:
            clean_name = Path(single_file.name).name
            items.append((clean_name, single_file.getvalue()))

    if valid_source:
        records, folder_stats, skipped, summary_csv, folder_csv, idx_to_label = run_sorting(
            items=items,
            output_dir=output_dir,
            ckpt_path=ckpt_path,
            low_conf_threshold=review_threshold_pct / 100.0,
        )

        stage_names = [idx_to_label[i] for i in range(len(idx_to_label))]
        eval_res, eval_err = None, None
        has_ground_truth = False
        unmatched_files: list[str] = []
        debug_info: dict = {}
        gt_signature = None

        if gt_file is not None and records:
            gt_df = read_gt_csv(gt_file)
            annotated, match_err, unmatched_files, debug_info = match_ground_truth_to_records(
                records, gt_df, stage_names
            )
            records = annotated
            has_ground_truth = True
            gt_signature = (gt_file.name, gt_file.size, len(records))
            eval_res, eval_err = compute_evaluation(records, stage_names)
            if match_err:
                eval_err = match_err
            write_predictions_summary_csv(
                summary_csv=summary_csv,
                records=records,
                stage_names=stage_names,
                has_ground_truth=True,
                eval_res=eval_res,
            )

        zip_bytes = build_export_zip(output_dir, eval_res=eval_res) if records else None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        st.session_state["last_run"] = {
            "records": records,
            "folder_stats": folder_stats,
            "skipped": skipped,
            "summary_csv": str(summary_csv),
            "folder_csv": str(folder_csv),
            "stage_names": stage_names,
            "has_ground_truth": has_ground_truth,
            "gt_signature": gt_signature,
            "unmatched_files": unmatched_files,
            "debug_info": debug_info,
            "eval_res": eval_res,
            "eval_err": eval_err,
            "review_threshold_pct": review_threshold_pct,
            "zip_bytes": zip_bytes,
            "zip_name": f"diaretai_export_{timestamp}.zip",
        }

if "last_run" in st.session_state:
    run = st.session_state["last_run"]

    if gt_file is not None and run.get("records"):
        gt_signature = (gt_file.name, gt_file.size, len(run["records"]))
        if run.get("gt_signature") != gt_signature:
            gt_df = read_gt_csv(gt_file)
            stage_names = run.get("stage_names", list(DEFAULT_IDX_TO_LABEL.values()))
            annotated, match_err, unmatched_files, debug_info = match_ground_truth_to_records(
                run["records"], gt_df, stage_names
            )
            eval_res, eval_err = compute_evaluation(annotated, stage_names)
            if match_err:
                eval_err = match_err

            summary_csv = Path(run["summary_csv"])
            write_predictions_summary_csv(
                summary_csv=summary_csv,
                records=annotated,
                stage_names=stage_names,
                has_ground_truth=True,
                eval_res=eval_res,
            )

            output_dir = summary_csv.parent
            zip_bytes = (
                build_export_zip(output_dir, eval_res=eval_res)
                if output_dir.exists()
                else run.get("zip_bytes")
            )

            run.update({
                "records": annotated,
                "has_ground_truth": True,
                "gt_signature": gt_signature,
                "unmatched_files": unmatched_files,
                "debug_info": debug_info,
                "eval_res": eval_res,
                "eval_err": eval_err,
                "zip_bytes": zip_bytes,
            })
            st.session_state["last_run"] = run

    records = run["records"]
    folder_stats = run["folder_stats"]
    skipped = run["skipped"]
    stage_names = run.get("stage_names", list(DEFAULT_IDX_TO_LABEL.values()))
    has_ground_truth = run.get("has_ground_truth", False)
    unmatched_files = run.get("unmatched_files", [])
    debug_info = run.get("debug_info", {})
    eval_res = run["eval_res"]
    eval_err = run["eval_err"]

    if not records:
        st.warning("No readable images were found in that selection.")
    else:
        populated = [f for f in folder_stats if f["count"] > 0]
        overall_conf = sum(r["confidence"] for r in records) / len(records)
        total_review = sum(r["needs_review"] for r in records)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images Sorted", len(records))
        c2.metric("Active Folders", len(populated))
        c3.metric("Overall Mean Confidence", f"{overall_conf * 100:.1f}%")
        c4.metric("Sent to Needs Review", total_review)

        if run["zip_bytes"] is not None:
            st.download_button(
                label="Download Sorted Folders & CSV Logs (.zip)",
                data=run["zip_bytes"],
                file_name=run["zip_name"],
                mime="application/zip",
                type="secondary",
                use_container_width=True,
            )

        if has_ground_truth:
            st.subheader("Ground Truth Evaluation")
            if eval_err:
                st.warning(eval_err)
            if debug_info:
                with st.expander("Match diagnostics"):
                    st.write(debug_info)
            if unmatched_files:
                with st.expander(f"Unmatched filenames ({len(unmatched_files)})"):
                    st.write(unmatched_files)

            eval_scope = st.radio(
                "Evaluation scope",
                ["All matched scans", "Confident only (excludes Needs Review)"],
                horizontal=True,
                key="eval_scope",
            )
            scoped_res, scoped_err = compute_scoped_evaluation(records, stage_names, eval_scope)

            if scoped_err:
                st.warning(scoped_err)
            elif scoped_res is not None:
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Matched Images", f"{scoped_res['matched_count']}/{scoped_res['total_sorted']}")
                e2.metric("Accuracy", f"{scoped_res['accuracy'] * 100:.1f}%")
                e3.metric("Macro F1 (active)", f"{scoped_res['macro_f1'] * 100:.1f}%")
                e4.metric("Errors Caught in Review", scoped_res["review_errors_caught"])

                chart_col, table_col = st.columns([1.05, 1.35])
                with chart_col:
                    cm_fig = plot_confusion_matrix(scoped_res["cm_df"])
                    st.pyplot(cm_fig, use_container_width=True)
                    plt.close(cm_fig)
                    st.markdown(
                        '<div class="legend-note">Key: 0 = Healthy, 1 = Mild DR, 2 = Moderate DR, 3 = Severe DR, 4 = Proliferative DR</div>',
                        unsafe_allow_html=True,
                    )
                with table_col:
                    st.markdown("**Per-Class Metrics**")
                    st.dataframe(scoped_res["per_class_df"], use_container_width=True, hide_index=True)

        st.subheader("Folder Confidence Breakdown")
        cols = st.columns(2)
        for i, fs in enumerate(folder_stats):
            with cols[i % 2]:
                conf_pct = fs["mean_confidence"] * 100
                min_pct = fs["min_confidence"] * 100
                card_class = "folder-card review-card" if fs["is_review"] else "folder-card"

                if fs["count"] == 0:
                    note = "No images routed here"
                elif fs["is_review"]:
                    note = f"Below {run['review_threshold_pct']}% threshold | min {min_pct:.1f}%"
                else:
                    note = f"Mean {conf_pct:.1f}% | min {min_pct:.1f}%"

                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div class="folder-title">{fs['folder']} ({fs['count']})</div>
                        <div class="subtle">{note}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.subheader("Predictions Table")
        filtered_records = (
            records
            if table_folder_filter == "All folders"
            else [r for r in records if r["destination_folder"] == table_folder_filter]
        )
        if filtered_records:
            st.dataframe(pd.DataFrame(filtered_records), use_container_width=True, hide_index=True)
        else:
            st.info(f"No images in '{table_folder_filter}'.")

        if skipped:
            with st.expander(f"Skipped files ({len(skipped)})"):
                st.write(skipped)