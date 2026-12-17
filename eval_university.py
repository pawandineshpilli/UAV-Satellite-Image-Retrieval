import os
import gc
import time
import argparse
import numpy as np
import torch
from dataclasses import dataclass
from torch.utils.data import DataLoader

from sample4geo.dataset.university import U1652DatasetEval, get_transforms
from sample4geo.evaluate.university import eval_query
from sample4geo.trainer import predict
from sample4geo.model import TimmModel


@dataclass
class Configuration:

    # ------------------------------------------------------------------------- #
    # Model
    # ------------------------------------------------------------------------- #

    model: str = 'convnext_base.fb_in22k_ft_in1k_384'
    img_size: int = 384

    # ------------------------------------------------------------------------- #
    # Evaluation settings
    # ------------------------------------------------------------------------- #

    batch_size: int = 32                 # 32 fits safely inside 4GB VRAM (RTX 2050)
    verbose: bool = True
    gpu_ids: tuple = (0,)
    normalize_features: bool = True
    eval_gallery_n: int = -1            # -1 = use complete gallery (951 satellite images)

    # ------------------------------------------------------------------------- #
    # Dataset & Corruption settings
    # ------------------------------------------------------------------------- #

    dataset: str = 'U1652-D2S'          # Drone → Satellite
    corruption: str = 'gaussian_noise'
    severities: tuple = (1, 2, 3, 4, 5) # Evaluate all 5 severities by default

    # Pretrained checkpoint (Epoch 6 fine-tuned weights)
    checkpoint_start: str = (
        r"F:\weights_e6.pth"
        if os.path.exists(r"F:\weights_e6.pth")
        else "./university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261014_192120/weights_e6.pth"
    )

    # ------------------------------------------------------------------------- #
    # DataLoader & Device
    # ------------------------------------------------------------------------- #

    num_workers: int = 0 if os.name == 'nt' else 4
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


def resolve_gallery_folder():
    """Auto-resolve clean satellite gallery folder."""
    candidates = [
        "./data/U1652/test/gallery_satellite",
        "F:/U1652/test/gallery_satellite",
    ]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    return candidates[0]


def resolve_query_folder(severity, base_root=None):
    """Auto-resolve degraded drone query folder for a given severity."""
    if base_root and os.path.exists(os.path.join(base_root, f"severity_{severity}", "query_drone")):
        return os.path.abspath(os.path.join(base_root, f"severity_{severity}", "query_drone"))

    candidates = [
        f"F:/gaussian_noise/severity_{severity}/query_drone",
        f"F:/U1652_corrupted/test/gaussian_noise/severity_{severity}/query_drone",
        f"./data/U1652_corrupted/test/gaussian_noise/severity_{severity}/query_drone",
        f"./data/gaussian_noise/severity_{severity}/query_drone",
    ]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    return candidates[0]


def evaluate_query_against_gallery(config, model, query_loader, img_features_gallery, ids_gallery, desc="Evaluating"):
    """
    Evaluates query features against pre-extracted gallery features.
    Computes Recall@1, Recall@5, Recall@10, Recall@top1, and average precision (AP).
    """
    print(f"\n[{desc}] Extracting Query Features...")
    img_features_query, ids_query = predict(config, model, query_loader)

    gl = ids_gallery.cpu().numpy()
    ql = ids_query.cpu().numpy()

    print(f"[{desc}] Computing Ranking Scores ({len(ids_query)} queries vs {len(ids_gallery)} gallery)...")
    from tqdm import tqdm
    CMC = torch.IntTensor(len(ids_gallery)).zero_()
    ap = 0.0

    for i in tqdm(range(len(ids_query)), desc=desc):
        ap_tmp, CMC_tmp = eval_query(img_features_query[i], ql[i], img_features_gallery, gl)
        if CMC_tmp[0] == -1:
            continue
        CMC = CMC + CMC_tmp
        ap += ap_tmp

    AP = (ap / len(ids_query)) * 100.0
    CMC = CMC.float() / len(ids_query)
    top1 = round(len(ids_gallery) * 0.01)

    r1 = CMC[0].item() * 100.0
    r5 = CMC[4].item() * 100.0
    r10 = CMC[9].item() * 100.0
    r_top1 = CMC[top1].item() * 100.0

    # Clean up query features from GPU memory
    del img_features_query, ids_query
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        'r1': r1,
        'r5': r5,
        'r10': r10,
        'r_top1': r_top1,
        'ap': AP
    }
    return metrics


def print_and_format_summary(results_dict, checkpoint_path):
    """Formats and prints a comprehensive table with results across all severities."""
    lines = []
    lines.append("\n" + "=" * 90)
    lines.append("            UNIVERSITY-1652: GAUSSIAN NOISE EVALUATION SUMMARY (ALL SEVERITIES)")
    lines.append(f"  Checkpoint: {checkpoint_path}")
    lines.append("=" * 90)
    lines.append(f"{'Severity':<18} | {'Recall@1 (%)':<13} | {'Recall@5 (%)':<13} | {'Recall@10 (%)':<13} | {'Recall@top1 (%)':<15} | {'mAP (%)':<10}")
    lines.append("-" * 90)

    r1_list, r5_list, r10_list, top1_list, ap_list = [], [], [], [], []

    for sev in sorted(results_dict.keys()):
        m = results_dict[sev]
        r1_list.append(m['r1'])
        r5_list.append(m['r5'])
        r10_list.append(m['r10'])
        top1_list.append(m['r_top1'])
        ap_list.append(m['ap'])

        sev_label = f"Gaussian Sev {sev}" if sev > 0 else "Clean (Sev 0)"
        lines.append(
            f"{sev_label:<18} | {m['r1']:>12.2f}% | {m['r5']:>12.2f}% | {m['r10']:>12.2f}% | {m['r_top1']:>14.2f}% | {m['ap']:>9.2f}%"
        )

    if len(r1_list) > 1:
        lines.append("-" * 90)
        mean_label = f"Mean (Sev {min(results_dict.keys())}-{max(results_dict.keys())})"
        lines.append(
            f"{mean_label:<18} | {np.mean(r1_list):>12.2f}% | {np.mean(r5_list):>12.2f}% | {np.mean(r10_list):>12.2f}% | {np.mean(top1_list):>14.2f}% | {np.mean(ap_list):>9.2f}%"
        )

    lines.append("=" * 90 + "\n")
    report_text = "\n".join(lines)
    print(report_text)
    return report_text


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Sample4Geo on Gaussian Noise Severities (University-1652).")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model weights checkpoint (.pth). Defaults to Epoch 6 checkpoint."
    )
    parser.add_argument(
        "--severities",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="List of Gaussian noise severities to evaluate (default: 1 2 3 4 5)."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for feature extraction (default: 32, fits 4GB GPU)."
    )
    parser.add_argument(
        "--gaussian-root",
        type=str,
        default=None,
        help="Root directory containing severity_1 .. severity_5 query_drone folders."
    )
    parser.add_argument(
        "--gallery-folder",
        type=str,
        default=None,
        help="Directory containing clean satellite gallery images."
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="F:/gaussian_noise_eval_results.txt",
        help="File to save final results summary table (defaults to F: drive)."
    )

    args = parser.parse_args()

    config = Configuration()
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.checkpoint:
        config.checkpoint_start = args.checkpoint
    config.severities = tuple(args.severities)

    print("\n" + "=" * 90)
    print(" SAMPLE4GEO - UNIVERSITY-1652 MULTI-SEVERITY GAUSSIAN EVALUATION")
    print("=" * 90)
    print(f"Model:               {config.model}")
    print(f"Image Size:          {config.img_size}x{config.img_size}")
    print(f"Batch Size:          {config.batch_size}")
    print(f"Device:              {config.device}")
    print(f"Severities to test:  {list(config.severities)}")
    print(f"Checkpoint Target:   {config.checkpoint_start}")

    # ------------------------------------------------------------------------- #
    # Resolve Paths
    # ------------------------------------------------------------------------- #
    gallery_folder = args.gallery_folder or resolve_gallery_folder()
    print(f"Gallery Folder:      {gallery_folder}")
    if not os.path.exists(gallery_folder):
        raise FileNotFoundError(f"Gallery folder not found: {gallery_folder}")

    query_folders = {}
    for s in config.severities:
        q_path = resolve_query_folder(s, base_root=args.gaussian_root)
        print(f"  Severity {s} Query:   {q_path} (Exists: {os.path.exists(q_path)})")
        if not os.path.exists(q_path):
            raise FileNotFoundError(f"Query folder for severity {s} not found at: {q_path}")
        query_folders[s] = q_path

    # ------------------------------------------------------------------------- #
    # Initialize Model
    # ------------------------------------------------------------------------- #
    print("\nInitializing model...")
    model = TimmModel(
        config.model,
        pretrained=True,
        img_size=config.img_size
    )

    data_config = model.get_config()
    mean = data_config["mean"]
    std = data_config["std"]
    img_size = (config.img_size, config.img_size)

    # ------------------------------------------------------------------------- #
    # Load Pretrained Checkpoint
    # ------------------------------------------------------------------------- #
    if config.checkpoint_start is not None:
        if not os.path.exists(config.checkpoint_start):
            raise FileNotFoundError(f"Checkpoint file not found: {config.checkpoint_start}")

        print(f"\nLoading checkpoint from: {config.checkpoint_start}")
        model_state_dict = torch.load(
            config.checkpoint_start,
            map_location=torch.device('cpu')
        )

        # Handle 'module.' prefix if saved with DataParallel
        if any(k.startswith('module.') for k in model_state_dict.keys()):
            model_state_dict = {
                (k[7:] if k.startswith('module.') else k): v
                for k, v in model_state_dict.items()
            }

        load_res = model.load_state_dict(
            model_state_dict,
            strict=False
        )
        print(f"Checkpoint loaded successfully! (Missing keys: {len(load_res.missing_keys)}, Unexpected: {len(load_res.unexpected_keys)})")

    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)

    model = model.to(config.device)
    model.eval()

    # ------------------------------------------------------------------------- #
    # Transforms
    # ------------------------------------------------------------------------- #
    val_transforms, _, _ = get_transforms(
        img_size,
        mean=mean,
        std=std
    )

    # ------------------------------------------------------------------------- #
    # Pre-Extract Gallery Features (Clean Satellite Images - 1 Time)
    # ------------------------------------------------------------------------- #
    print("\n" + "-" * 90)
    print("STEP 1: Extracting Clean Satellite Gallery Features (Computed once for all severities)")
    print("-" * 90)

    # We use sample_ids from Severity 1 query dataset to set up proper gallery matching
    ref_query_dataset = U1652DatasetEval(
        data_folder=query_folders[config.severities[0]],
        mode="query",
        transforms=val_transforms
    )

    gallery_dataset_test = U1652DatasetEval(
        data_folder=gallery_folder,
        mode="gallery",
        transforms=val_transforms,
        sample_ids=ref_query_dataset.get_sample_ids(),
        gallery_n=config.eval_gallery_n
    )

    gallery_dataloader_test = DataLoader(
        gallery_dataset_test,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True
    )

    print(f"Gallery Images: {len(gallery_dataset_test)} images loaded.")
    img_features_gallery, ids_gallery = predict(config, model, gallery_dataloader_test)
    print(f"Gallery Features extracted: Shape {img_features_gallery.shape}")

    # Free reference dataset
    del ref_query_dataset, gallery_dataset_test, gallery_dataloader_test
    gc.collect()

    # ------------------------------------------------------------------------- #
    # STEP 2: Evaluate All Severities
    # ------------------------------------------------------------------------- #
    all_results = {}

    for sev in config.severities:
        print("\n" + "=" * 90)
        print(f"STEP 2.{sev}: EVALUATING GAUSSIAN NOISE - SEVERITY {sev}/5")
        print(f"Query Path: {query_folders[sev]}")
        print("=" * 90)

        query_dataset = U1652DatasetEval(
            data_folder=query_folders[sev],
            mode="query",
            transforms=val_transforms
        )

        query_dataloader = DataLoader(
            query_dataset,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            shuffle=False,
            pin_memory=True
        )

        print(f"Severity {sev} Query Images: {len(query_dataset)}")

        metrics = evaluate_query_against_gallery(
            config=config,
            model=model,
            query_loader=query_dataloader,
            img_features_gallery=img_features_gallery,
            ids_gallery=ids_gallery,
            desc=f"Gaussian Noise Sev {sev}"
        )

        all_results[sev] = metrics

        print(
            f"\n--> Severity {sev} Results: "
            f"Recall@1: {metrics['r1']:.2f}% | "
            f"Recall@5: {metrics['r5']:.2f}% | "
            f"Recall@10: {metrics['r10']:.2f}% | "
            f"Recall@top1: {metrics['r_top1']:.2f}% | "
            f"mAP: {metrics['ap']:.2f}%"
        )

        del query_dataset, query_dataloader
        gc.collect()

    # ------------------------------------------------------------------------- #
    # STEP 3: Final Summary Table of All Severities
    # ------------------------------------------------------------------------- #
    summary_text = print_and_format_summary(all_results, config.checkpoint_start)

    # Save summary report safely to F: drive
    try:
        with open(args.output_file, "w", encoding="utf-8") as f:
            f.write(summary_text)
        print(f"[INFO] Summary results report saved to: {os.path.abspath(args.output_file)}")
    except Exception as e:
        print(f"[NOTE] Could not write report file ({e}). All results are displayed above.")
