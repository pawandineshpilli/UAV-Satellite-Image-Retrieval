import os
import sys
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

from sample4geo.dataset.university import get_transforms
from sample4geo.model import TimmModel


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Single Corrupted Drone Image on Fine-Tuned Sample4Geo")
    parser.add_argument(
        "--query_image",
        type=str,
        default="./data/U1652/test/query_drone/0000/image-01.jpeg",
        help="Path to query drone image (clean or pre-corrupted)."
    )
    parser.add_argument(
        "--corruption",
        type=str,
        default="gaussian_noise",
        choices=["none", "gaussian_noise", "motion_blur", "brightness", "jpeg_compression"],
        help="Type of corruption to apply on the fly (set to 'none' if query_image is already corrupted)."
    )
    parser.add_argument(
        "--severity",
        type=int,
        default=5,
        choices=[1, 2, 3, 4, 5],
        help="Severity level of corruption (1 to 5)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261014_192120/weights_e6.pth",
        help="Path to fine-tuned weights checkpoint (default: Epoch 6 weights)."
    )
    parser.add_argument(
        "--gallery_folder",
        type=str,
        default="./data/U1652/test/gallery_satellite",
        help="Path to clean satellite gallery folder."
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of top retrieved satellite images to report."
    )
    parser.add_argument(
        "--output_plot",
        type=str,
        default="single_prediction_result.png",
        help="Output image path for visual comparison."
    )
    parser.add_argument(
        "--cache_gallery",
        type=str,
        default="gallery_features_cache.pt",
        help="File path to cache satellite gallery embeddings for faster re-runs."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device (cuda or cpu)."
    )
    return parser.parse_args()


def load_fine_tuned_model(model_name, checkpoint_path, img_size, device):
    print(f"\n[1/4] Loading model: {model_name}...")
    model = TimmModel(model_name=model_name, pretrained=False, img_size=img_size)

    # Resolve fallback paths if checkpoint not at default
    candidates = [
        checkpoint_path,
        r"F:\weights_e6.pth",
        r"./university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261014_192120/weights_e6.pth",
        r"./pretrained/university/convnext_base.fb_in22k_ft_in1k_384/weights_e1_0.9507.pth"
    ]
    resolved_ckpt = None
    for c in candidates:
        if c and os.path.exists(c):
            resolved_ckpt = c
            break

    if resolved_ckpt is None:
        raise FileNotFoundError(f"Checkpoint not found. Checked: {candidates}")

    print(f"      Loading weights from: {resolved_ckpt}")
    state_dict = torch.load(resolved_ckpt, map_location="cpu")
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    clean_state_dict = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(clean_state_dict, strict=False)
    model.to(device)
    model.eval()
    print("      Model loaded and set to evaluation mode.")
    return model


def apply_corruption_if_needed(img_rgb, corruption_type, severity):
    if corruption_type == "none" or corruption_type is None:
        return img_rgb, "No Corruption (Clean Image)"
    
    from imagecorruptions import corrupt
    corr_map = {
        "gaussian_noise": "gaussian_noise",
        "motion_blur": "motion_blur",
        "brightness": "brightness",
        "jpeg_compression": "jpeg_compression"
    }
    target_corr = corr_map.get(corruption_type, corruption_type)
    print(f"\n[2/4] Applying '{target_corr}' at Severity {severity}...")
    corrupted = corrupt(img_rgb, corruption_name=target_corr, severity=severity)
    desc = f"{target_corr.replace('_', ' ').title()} (Severity {severity})"
    return corrupted, desc


def extract_gallery_features(model, gallery_folder, transform, device, cache_file):
    if cache_file and os.path.exists(cache_file):
        print(f"\n[3/4] Loading cached gallery features from: {cache_file}")
        cached = torch.load(cache_file, map_location="cpu")
        return cached["features"].to(device), cached["ids"], cached["paths"]

    print(f"\n[3/4] Extracting features for satellite gallery ({gallery_folder})...")
    if not os.path.exists(gallery_folder):
        raise FileNotFoundError(f"Gallery folder does not exist: {gallery_folder}")

    gallery_items = []
    for root, _, files in sorted(os.walk(gallery_folder)):
        for f in sorted(files):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                building_id = os.path.basename(root)
                full_path = os.path.join(root, f)
                gallery_items.append((building_id, full_path))

    if len(gallery_items) == 0:
        raise RuntimeError(f"No satellite images found in {gallery_folder}")

    print(f"      Found {len(gallery_items)} gallery satellite images.")

    features_list = []
    ids_list = []
    paths_list = []

    batch_size = 32
    for i in range(0, len(gallery_items), batch_size):
        batch_items = gallery_items[i:i + batch_size]
        tensors = []
        for b_id, p in batch_items:
            img = cv2.imread(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            augmented = transform(image=img)
            tensors.append(augmented["image"])
            ids_list.append(b_id)
            paths_list.append(p)

        batch_tensors = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = model(batch_tensors)
            feats = F.normalize(feats, p=2, dim=-1)
            features_list.append(feats.cpu())

    gallery_features = torch.cat(features_list, dim=0).to(device)

    if cache_file:
        try:
            torch.save({
                "features": gallery_features.cpu(),
                "ids": ids_list,
                "paths": paths_list
            }, cache_file)
            print(f"      Gallery features cached to {cache_file}")
        except Exception as e:
            print(f"      Warning: could not write cache: {e}")

    return gallery_features, ids_list, paths_list


def main():
    args = parse_args()

    print("=" * 80)
    print("   SAMPLE4GEO SINGLE CORRUPTED QUERY GEO-LOCALIZATION EVALUATION")
    print("=" * 80)
    print(f"Device:              {args.device}")
    print(f"Query Image:         {args.query_image}")
    print(f"Corruption:          {args.corruption} (Severity: {args.severity})")
    print(f"Checkpoint:          {args.checkpoint}")
    print(f"Satellite Gallery:   {args.gallery_folder}")
    print("=" * 80)

    if not os.path.exists(args.query_image):
        raise FileNotFoundError(f"Input query image not found at: {args.query_image}")

    # Infer Ground Truth Location ID from parent folder if standard University-1652 format
    parent_dir = os.path.basename(os.path.dirname(os.path.abspath(args.query_image)))
    ground_truth_id = parent_dir if parent_dir.isdigit() else "Unknown"

    # 1. Load image & apply corruption
    raw_bgr = cv2.imread(args.query_image)
    if raw_bgr is None:
        raise ValueError(f"Failed to read image at: {args.query_image}")
    query_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

    processed_rgb, corr_description = apply_corruption_if_needed(
        query_rgb, args.corruption, args.severity
    )

    # 2. Setup transforms and model
    img_size = (384, 384)
    model = load_fine_tuned_model(
        model_name="convnext_base.fb_in22k_ft_in1k_384",
        checkpoint_path=args.checkpoint,
        img_size=384,
        device=args.device
    )

    data_config = model.get_config()
    val_transforms, _, _ = get_transforms(
        img_size=img_size,
        mean=data_config["mean"],
        std=data_config["std"]
    )

    # 3. Extract Gallery Features
    gallery_feats, gallery_ids, gallery_paths = extract_gallery_features(
        model=model,
        gallery_folder=args.gallery_folder,
        transform=val_transforms,
        device=args.device,
        cache_file=args.cache_gallery
    )

    # 4. Extract Query Feature
    print("\n[4/4] Extracting query representation and computing cosine matching...")
    augmented_query = val_transforms(image=processed_rgb)["image"].unsqueeze(0).to(args.device)

    with torch.no_grad():
        query_feat = model(augmented_query)
        query_feat = F.normalize(query_feat, p=2, dim=-1)

    # 5. Compute Cosine Similarity against all gallery images
    similarity_scores = (gallery_feats @ query_feat.T).squeeze(1).cpu().numpy()

    # Sort descending
    ranked_indices = np.argsort(similarity_scores)[::-1]

    top1_idx = ranked_indices[0]
    top1_id = gallery_ids[top1_idx]
    top1_path = gallery_paths[top1_idx]
    top1_score = similarity_scores[top1_idx]

    is_top1_correct = (str(top1_id) == str(ground_truth_id)) if ground_truth_id != "Unknown" else "N/A"

    # Print Results
    print("\n" + "=" * 80)
    print("                    RETRIEVAL PREDICTION RESULTS")
    print("=" * 80)
    print(f"Ground Truth Location ID : {ground_truth_id}")
    print(f"Predicted Location ID    : {top1_id}")
    print(f"Top-1 Cosine Similarity  : {top1_score:.4f}")
    if is_top1_correct is True:
        print("Match Status             : [SUCCESS / HIT] True satellite location retrieved at Rank 1!")
    elif is_top1_correct is False:
        print("Match Status             : [MISMATCH] Top-1 prediction did not match ground truth ID.")
    else:
        print("Match Status             : [UNVERIFIED] Ground truth ID not inferred from file path.")
    print("-" * 80)
    print(f"Top-1 Satellite File     : {top1_path}")
    print("-" * 80)
    print(f"Top-{args.top_k} Retrieved Satellite Candidates:")
    print(f"{'Rank':<6} {'Building ID':<15} {'Cosine Similarity':<20} {'Is Match?':<12} {'Satellite Path'}")
    print("-" * 80)

    for rank in range(min(args.top_k, len(ranked_indices))):
        idx = ranked_indices[rank]
        cand_id = gallery_ids[idx]
        score = similarity_scores[idx]
        cand_path = gallery_paths[idx]
        hit_str = "YES (HIT)" if str(cand_id) == str(ground_truth_id) else "NO"
        print(f"#{rank + 1:<5} {cand_id:<15} {score:<20.4f} {hit_str:<12} {cand_path}")
    print("=" * 80)

    # 6. Generate Visual Plot
    top1_img_bgr = cv2.imread(top1_path)
    top1_img_rgb = cv2.cvtColor(top1_img_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Query Image
    axes[0].imshow(processed_rgb)
    axes[0].set_title(f"Input Drone Query\nGround Truth ID: {ground_truth_id}\nCorruption: {corr_description}", fontsize=11)
    axes[0].axis("off")

    # Matched Satellite Image
    axes[1].imshow(top1_img_rgb)
    match_title = "MATCH: SUCCESS" if is_top1_correct is True else ("MATCH: MISMATCH" if is_top1_correct is False else "PREDICTED")
    title_color = "green" if is_top1_correct is True else "blue"
    axes[1].set_title(f"Top-1 Retrieved Satellite Image\nPredicted ID: {top1_id} | Sim: {top1_score:.4f}\n[{match_title}]",
                      fontsize=11, color=title_color, fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(args.output_plot, dpi=200, bbox_inches="tight")
    print(f"\nVisual comparison saved to: {os.path.abspath(args.output_plot)}")


if __name__ == "__main__":
    main()
