import os
import numpy as np
from imagecorruptions import corrupt
from PIL import Image
from tqdm import tqdm

# Original clean U1652 test drone queries
input_folder = './data/U1652/test/query_drone'

# Where corrupted JPEG images will be stored
output_root = './data/U1652_corrupted/test/jpeg_compression'

# JPEG corruption severities
severities = [1, 2, 3, 4, 5]

# Find all images
image_files = []

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(os.path.join(root, file))

print(f'Total images found: {len(image_files)}')

# Process every severity
for severity in severities:

    output_folder = os.path.join(
        output_root,
        f'severity_{severity}',
        'query_drone'
    )

    os.makedirs(output_folder, exist_ok=True)

    print(f'\nProcessing JPEG Compression - Severity {severity}')

    for image_path in tqdm(image_files):

        # Preserve original folder structure
        relative_path = os.path.relpath(
            image_path,
            input_folder
        )

        output_path = os.path.join(
            output_folder,
            relative_path
        )

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        # Read image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)

        # Apply JPEG compression corruption
        corrupted = corrupt(
            image,
            corruption_name='jpeg_compression',
            severity=severity
        )

        # Save corrupted image
        Image.fromarray(corrupted).save(
            output_path,
            quality=95
        )

print('\nJPEG Compression degradation complete!')