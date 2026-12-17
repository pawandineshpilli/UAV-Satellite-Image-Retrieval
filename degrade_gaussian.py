from imagecorruptions import corrupt
from PIL import Image
import numpy as np
import os

# Original UAV query images
input_dir = "data/U1652/test/query_drone"

# New corrupted dataset
output_root = "data/U1652_corrupted/test"

# Test only Gaussian noise for now
corruption = "gaussian_noise"

# All 5 severity levels
severities = [1, 2, 3, 4, 5]


def degrade_dataset():

    if not os.path.exists(input_dir):
        print("ERROR: Input folder does not exist:")
        print(input_dir)
        return

    for severity in severities:

        print("\n========================================")
        print("CORRUPTION:", corruption)
        print("SEVERITY:", severity)
        print("========================================")

        out_dir = os.path.join(
            output_root,
            corruption,
            f"severity_{severity}",
            "query_drone"
        )

        os.makedirs(out_dir, exist_ok=True)

        image_count = 0

        # Go through 0000, 0001, 0002, ...
        for folder_name in sorted(os.listdir(input_dir)):

            input_folder = os.path.join(
                input_dir,
                folder_name
            )

            if not os.path.isdir(input_folder):
                continue

            output_folder = os.path.join(
                out_dir,
                folder_name
            )

            os.makedirs(output_folder, exist_ok=True)

            # Process images
            for fname in sorted(os.listdir(input_folder)):

                if not fname.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue

                input_path = os.path.join(
                    input_folder,
                    fname
                )

                output_path = os.path.join(
                    output_folder,
                    fname
                )

                # Open original image
                img = np.array(
                    Image.open(input_path).convert("RGB")
                )

                # Apply Gaussian noise
                corrupted_img = corrupt(
                    img,
                    corruption_name=corruption,
                    severity=severity
                )

                # Save corrupted image
                Image.fromarray(corrupted_img).save(
                    output_path
                )

                image_count += 1

                if image_count % 500 == 0:
                    print(
                        f"Severity {severity}: "
                        f"processed {image_count} images..."
                    )

        print(
            f"Finished severity {severity}: "
            f"{image_count} images"
        )

    print("\n========================================")
    print("GAUSSIAN NOISE COMPLETED")
    print("========================================")


if __name__ == "__main__":
    degrade_dataset()