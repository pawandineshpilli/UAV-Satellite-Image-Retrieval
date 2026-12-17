import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from imagecorruptions import corrupt
from concurrent.futures import ProcessPoolExecutor, as_completed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate corrupted training drone images for JPEG Compression with resume support."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="./data/University-1652-HF/train/drone",
        help="Path to clean training drone source images (read-only)."
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="./data/U1652_corrupted/train/jpeg_compression",
        help="Root directory where jpeg_compression corrupted images will be saved."
    )
    parser.add_argument(
        "--severities",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="Severity levels to generate (default: 1 2 3 4 5)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel worker processes (default: 8)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan files and print plan without creating or saving any images."
    )
    return parser.parse_args()


def process_image(task):
    """
    Worker function to corrupt and save a single image.
    Supports resume: skips if target file already exists and is non-empty.
    """
    input_path, output_path, severity, corruption_name = task

    # Resume support: skip already generated valid images
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return "skipped"

    try:
        # Load clean source image (read-only)
        img = Image.open(input_path).convert("RGB")
        img_np = np.array(img)

        # Apply corruption
        corrupted_np = corrupt(img_np, corruption_name=corruption_name, severity=severity)

        # Save with quality=95 to avoid double compression
        Image.fromarray(corrupted_np).save(output_path, quality=95)
        return "generated"

    except Exception as e:
        return f"error: {str(e)}"


def collect_images(input_dir):
    """
    Collects relative paths for all image files while preserving folder structure.
    Returns:
        buildings: list of unique building folder names
        relative_image_paths: list of relative paths (e.g., '0001/image-01.jpeg')
    """
    buildings = set()
    relative_image_paths = []

    for root, dirs, files in os.walk(input_dir):
        rel_dir = os.path.relpath(root, input_dir)
        if rel_dir != ".":
            buildings.add(rel_dir)

        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                rel_path = os.path.relpath(os.path.join(root, fname), input_dir)
                relative_image_paths.append(rel_path)

    relative_image_paths.sort()
    return sorted(list(buildings)), relative_image_paths


def main():
    args = parse_args()
    corruption_name = "jpeg_compression"

    print("=" * 60)
    print("  U1652 Training Data Corruption Pipeline - JPEG COMPRESSION")
    print("=" * 60)
    print(f"Clean Source (Read-Only): {os.path.abspath(args.input_dir)}")
    print(f"Output Root:             {os.path.abspath(args.output_root)}")
    print(f"Corruption:              {corruption_name}")
    print(f"Severities:              {args.severities}")
    print(f"Workers:                 {args.workers}")
    print(f"Dry Run Mode:            {args.dry_run}")
    print("=" * 60)

    # 1. Validate clean source exists
    if not os.path.exists(args.input_dir):
        print(f"\n[ERROR] Source folder does not exist: {args.input_dir}")
        return

    # 2. Collect all images and building IDs
    print("\nScanning clean drone source images...")
    buildings, image_rel_paths = collect_images(args.input_dir)
    total_images_per_severity = len(image_rel_paths)
    print(f"Found {len(buildings)} building folders.")
    print(f"Found {total_images_per_severity} clean drone images to process per severity.")
    print(f"Total images across {len(args.severities)} severities: {total_images_per_severity * len(args.severities)}")

    if total_images_per_severity == 0:
        print("[WARNING] No images found. Check input path.")
        return

    # 3. Process severity by severity
    for severity in args.severities:
        severity_drone_dir = os.path.join(
            args.output_root,
            f"severity_{severity}",
            "drone"
        )

        print(f"\n--- Preparing JPEG Compression - Severity {severity} ---")
        print(f"Target Directory: {severity_drone_dir}")

        if args.dry_run:
            # Check how many already exist
            already_done = sum(
                1 for p in image_rel_paths
                if os.path.exists(os.path.join(severity_drone_dir, p))
                and os.path.getsize(os.path.join(severity_drone_dir, p)) > 0
            )
            print(f"[DRY-RUN] Would process: {total_images_per_severity - already_done} images")
            print(f"[DRY-RUN] Already exists (would skip): {already_done} images")
            continue

        # Pre-create all building directories in advance to prevent multi-worker lock contention
        for b_dir in buildings:
            os.makedirs(os.path.join(severity_drone_dir, b_dir), exist_ok=True)

        # Build task list
        tasks = []
        already_done_count = 0
        for rel_path in image_rel_paths:
            inp = os.path.join(args.input_dir, rel_path)
            out = os.path.join(severity_drone_dir, rel_path)
            if os.path.exists(out) and os.path.getsize(out) > 0:
                already_done_count += 1
            else:
                tasks.append((inp, out, severity, corruption_name))

        print(f"Already completed: {already_done_count} images (will skip).")
        print(f"Remaining to generate: {len(tasks)} images.")

        if not tasks:
            print(f"Severity {severity} is already 100% complete! Skipping to next.")
            continue

        # Execute parallel generation
        generated_count = 0
        skipped_count = already_done_count
        error_count = 0

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_image, task) for task in tasks]

            with tqdm(total=len(tasks), desc=f"JPEG Comp Sev {severity}", unit="img") as pbar:
                for future in as_completed(futures):
                    res = future.result()
                    if res == "generated":
                        generated_count += 1
                    elif res == "skipped":
                        skipped_count += 1
                    else:
                        error_count += 1
                        print(f"\n[ERROR] {res}")
                    pbar.update(1)

        print(f"Severity {severity} complete -> Generated: {generated_count}, Skipped: {skipped_count}, Errors: {error_count}")

    print("\n" + "=" * 60)
    print("JPEG Compression corruption pipeline finished!")
    print("Clean satellite and clean drone sources remain untouched.")
    print("=" * 60)


if __name__ == "__main__":
    main()
