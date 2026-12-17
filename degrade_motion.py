import os
from imagecorruptions import corrupt
from PIL import Image
from tqdm import tqdm

input_folder = './data/U1652/test/query_drone'
output_root = './data/U1652_corrupted/test/motion_blur'

severities = [1, 2, 3, 4, 5]

image_files = []

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(os.path.join(root, file))

print(f'Total images found: {len(image_files)}')

for severity in severities:

    output_folder = os.path.join(
        output_root,
        f'severity_{severity}',
        'query_drone'
    )

    os.makedirs(output_folder, exist_ok=True)

    print(f'\nProcessing Motion Blur - Severity {severity}')

    for image_path in tqdm(image_files):

        relative_path = os.path.relpath(image_path, input_folder)
        output_path = os.path.join(output_folder, relative_path)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        image = Image.open(image_path).convert('RGB')
        image = imagecorrupt_array = __import__('numpy').array(image)

        corrupted = corrupt(
            image,
            corruption_name='motion_blur',
            severity=severity
        )

        Image.fromarray(corrupted).save(output_path)

print('\nMotion Blur degradation complete!')