import os
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset
import copy
from tqdm import tqdm
import time
import random

DEFAULT_CORRUPTIONS = ['brightness', 'gaussian_noise', 'jpeg_compression', 'motion_blur']
DEFAULT_SEVERITIES = [1, 2, 3, 4, 5]

DEFAULT_CORRUPTION_ROOTS = {
    'brightness': './data/U1652_corrupted/train/brightness',
    'gaussian_noise': './data/U1652_corrupted/train/gaussian_noise',
    'jpeg_compression': './data/U1652_corrupted/train/jpeg_compression',
    'motion_blur': 'F:/U1652_corrupted/train/motion_blur',
}

CORRUPTION_ROOT_CANDIDATES = {
    'brightness': [
        './data/U1652_corrupted/train/brightness',
        'D:/Sample4Geo/Sample4Geo/data/U1652_corrupted/train/brightness',
        'F:/U1652_corrupted/train/brightness',
    ],
    'gaussian_noise': [
        './data/U1652_corrupted/train/gaussian_noise',
        'D:/Sample4Geo/Sample4Geo/data/U1652_corrupted/train/gaussian_noise',
        'F:/U1652_corrupted/train/gaussian_noise',
    ],
    'jpeg_compression': [
        './data/U1652_corrupted/train/jpeg_compression',
        'D:/Sample4Geo/Sample4Geo/data/U1652_corrupted/train/jpeg_compression',
        'F:/U1652_corrupted/train/jpeg_compression',
    ],
    'motion_blur': [
        'F:/U1652_corrupted/train/motion_blur',
        './data/U1652_corrupted/train/motion_blur',
        'D:/Sample4Geo/Sample4Geo/data/U1652_corrupted/train/motion_blur',
    ],
}


def resolve_corruption_roots(custom_roots=None):
    """
    Resolves corruption roots across D: and F: drives with sensible fallbacks.
    """
    resolved = {}
    for corr in DEFAULT_CORRUPTIONS:
        if custom_roots and corr in custom_roots and os.path.exists(custom_roots[corr]):
            resolved[corr] = custom_roots[corr]
            continue
        candidates = CORRUPTION_ROOT_CANDIDATES.get(corr, [])
        for cand in candidates:
            if os.path.exists(cand):
                resolved[corr] = cand
                break
        if corr not in resolved and custom_roots and corr in custom_roots:
            resolved[corr] = custom_roots[corr]
        elif corr not in resolved and corr in DEFAULT_CORRUPTION_ROOTS:
            resolved[corr] = DEFAULT_CORRUPTION_ROOTS[corr]
    return resolved


def get_drone_structure(drone_dir):
    """
    Scans a drone directory with structure <drone_dir>/<building_id>/<file>.
    Returns dict: {building_id: [filename1, filename2, ...]}
    """
    data = {}
    if not os.path.exists(drone_dir):
        return data
    for entry in sorted(os.listdir(drone_dir)):
        b_path = os.path.join(drone_dir, entry)
        if os.path.isdir(b_path):
            files = sorted([f for f in os.listdir(b_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            if files:
                data[entry] = files
    return data


def get_data(path):
    data = {}
    for root, dirs, files in os.walk(path, topdown=False):
        for name in dirs:
            data[name] = {"path": os.path.join(root, name)}
            for _, _, files in os.walk(data[name]["path"], topdown=False):
                data[name]["files"] = files
                
    return data


class U1652DatasetTrain(Dataset):
    
    def __init__(self,
                 query_folder,
                 gallery_folder=None,
                 transforms_query=None,
                 transforms_gallery=None,
                 prob_flip=0.5,
                 shuffle_batch_size=128,
                 use_corruptions=False,
                 corruptions=('brightness', 'gaussian_noise', 'jpeg_compression', 'motion_blur'),
                 severities=(1, 2, 3, 4, 5),
                 corruption_roots=None,
                 sample_mode='dynamic',
                 clean_drone_folder=None):
        super().__init__()
 
        self.transforms_query = transforms_query
        self.transforms_gallery = transforms_gallery
        self.prob_flip = prob_flip
        self.shuffle_batch_size = shuffle_batch_size
        self.sample_mode = sample_mode
        self.corruptions = list(corruptions)
        self.severities = list(severities)

        # Auto-detect corruption mode if gallery_folder is omitted or special
        auto_corruption = (
            gallery_folder is None
            or gallery_folder == 'corrupted'
            or isinstance(gallery_folder, (list, tuple, dict))
            or corruption_roots is not None
        )
        self.use_corruptions = bool(use_corruptions or auto_corruption)

        # Load clean satellite images (query)
        self.query_dict = get_data(query_folder)

        if self.use_corruptions:
            # For corrupted-training mode, disable extra drone augmentations
            # (compression, brightness/color jitter, blur, sharpening, dropout)
            # and keep only resize, normalize, and tensor conversion.
            if isinstance(self.transforms_gallery, A.Compose):
                keep_types = (A.Resize, A.Normalize, ToTensorV2)
                minimal_transforms = [tr for tr in self.transforms_gallery.transforms if isinstance(tr, keep_types)]
                self.transforms_gallery = A.Compose(minimal_transforms)

            if isinstance(gallery_folder, dict) and corruption_roots is None:
                corruption_roots = gallery_folder

            self.corruption_roots = resolve_corruption_roots(corruption_roots)

            # Discover drone building structure and filenames
            drone_dict = {}
            if clean_drone_folder and os.path.exists(clean_drone_folder):
                drone_dict = get_drone_structure(clean_drone_folder)
            elif gallery_folder and isinstance(gallery_folder, str) and os.path.exists(gallery_folder) and gallery_folder != 'corrupted':
                drone_dict = get_drone_structure(gallery_folder)

            if not drone_dict and os.path.exists('./data/University-1652-HF/train/drone'):
                drone_dict = get_drone_structure('./data/University-1652-HF/train/drone')

            if not drone_dict:
                for c in self.corruptions:
                    root = self.corruption_roots.get(c)
                    if root and os.path.exists(root):
                        for s in self.severities:
                            d_path = os.path.join(root, f"severity_{s}", "drone")
                            if not os.path.exists(d_path):
                                d_path = os.path.join(root, f"severity_{s}")
                            drone_dict = get_drone_structure(d_path)
                            if drone_dict:
                                break
                    if drone_dict:
                        break

            # Preserve building IDs: intersection between clean query and drone
            self.ids = sorted(list(set(self.query_dict.keys()).intersection(drone_dict.keys())))
            self.drone_dict = drone_dict

            self.pairs = []
            if self.sample_mode == 'all':
                # Expand all pairs across all corruptions and severities
                for idx in self.ids:
                    query_img = "{}/{}".format(self.query_dict[idx]["path"],
                                               self.query_dict[idx]["files"][0])
                    for g in drone_dict[idx]:
                        for c in self.corruptions:
                            for s in self.severities:
                                corrupted_p = self.get_corrupted_path(c, s, f"{idx}/{g}")
                                self.pairs.append((idx, query_img, corrupted_p))
                self.samples = copy.deepcopy(self.pairs)
            else:
                # Maintain 1 instance per drone image (~37,854 pairs)
                for idx in self.ids:
                    query_img = "{}/{}".format(self.query_dict[idx]["path"],
                                               self.query_dict[idx]["files"][0])
                    for g in drone_dict[idx]:
                        self.pairs.append((idx, query_img, f"{idx}/{g}"))

                # Initial balanced dynamic assignment across all 20 conditions
                self.samples = self._generate_balanced_pairs()

        else:
            # Original dataset behavior preserved
            self.gallery_dict = get_data(gallery_folder)
            
            # use only folders that exists for both gallery and query
            self.ids = list(set(self.query_dict.keys()).intersection(self.gallery_dict.keys()))
            self.ids.sort()
            
            self.pairs = []
            
            for idx in self.ids:
                
                query_img = "{}/{}".format(self.query_dict[idx]["path"],
                                           self.query_dict[idx]["files"][0])
                
                gallery_path = self.gallery_dict[idx]["path"]
                gallery_imgs = self.gallery_dict[idx]["files"]
                
                for g in gallery_imgs:
                    self.pairs.append((idx, query_img, "{}/{}".format(gallery_path, g)))

            self.samples = copy.deepcopy(self.pairs)

    def _generate_balanced_pairs(self):
        """
        Generates an approximately balanced dynamic assignment across all 20 conditions
        (4 corruptions x 5 severities) for each drone image, maintaining 1 instance per image
        (~37,854 total pairs) while ensuring both global condition balance and per-building diversity.
        """
        conditions = [(c, s) for c in self.corruptions for s in self.severities]
        if not conditions or not hasattr(self, 'drone_dict') or not self.drone_dict:
            return copy.deepcopy(self.pairs)

        permuted_conditions = list(conditions)
        random.shuffle(permuted_conditions)
        base_shift = random.randint(0, len(conditions) - 1)

        assigned_pairs = []
        for i, idx in enumerate(self.ids):
            query_img = "{}/{}".format(self.query_dict[idx]["path"],
                                       self.query_dict[idx]["files"][0])
            files = self.drone_dict[idx]

            # Cyclic shift per building to ensure even distribution across conditions
            shift = (base_shift + i * 14) % len(conditions)
            shifted_conds = permuted_conditions[shift:] + permuted_conditions[:shift]
            reps = (len(files) // len(conditions)) + 1
            b_conds = (shifted_conds * reps)[:len(files)]
            random.shuffle(b_conds)

            for g, cond in zip(files, b_conds):
                assigned_pairs.append((idx, query_img, f"{idx}/{g}", cond))

        return assigned_pairs

    def get_corrupted_path(self, corruption, severity, rel_path):
        root = self.corruption_roots[corruption]
        p1 = os.path.normpath(os.path.join(root, f"severity_{severity}", "drone", rel_path))
        if os.path.exists(p1):
            return p1
        p2 = os.path.normpath(os.path.join(root, f"severity_{severity}", rel_path))
        if os.path.exists(p2):
            return p2
        return p1

    def __getitem__(self, index):
        sample = self.samples[index]
        if self.use_corruptions:
            if len(sample) == 4:
                idx, query_img_path, rel_path, (c, s) = sample
                gallery_img_path = self.get_corrupted_path(c, s, rel_path)
            elif self.sample_mode == 'dynamic':
                idx, query_img_path, rel_path = sample
                c = random.choice(self.corruptions)
                s = random.choice(self.severities)
                gallery_img_path = self.get_corrupted_path(c, s, rel_path)
            else:
                idx, query_img_path, gallery_img_path = sample
        else:
            idx, query_img_path, gallery_img_path = sample
        
        # for query there is only one file in folder
        query_img = cv2.imread(query_img_path)
        if query_img is None:
            raise FileNotFoundError(f"Failed to read query satellite image: {query_img_path}")
        query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)
        
        gallery_img = cv2.imread(gallery_img_path)
        if gallery_img is None:
            raise FileNotFoundError(f"Failed to read gallery drone image: {gallery_img_path}")
        gallery_img = cv2.cvtColor(gallery_img, cv2.COLOR_BGR2RGB)
        
        if np.random.random() < self.prob_flip:
            query_img = cv2.flip(query_img, 1)
            gallery_img = cv2.flip(gallery_img, 1) 
        
        # image transforms
        if self.transforms_query is not None:
            query_img = self.transforms_query(image=query_img)['image']
            
        if self.transforms_gallery is not None:
            gallery_img = self.transforms_gallery(image=gallery_img)['image']
        
        return query_img, gallery_img, idx

    def __len__(self):
        return len(self.samples)
    
    def shuffle(self):
        '''
        custom shuffle function for unique class_id sampling in batch
        '''
        print("\nShuffle Dataset:")
        
        if self.use_corruptions and self.sample_mode in ('dynamic', 'balanced', 'epoch'):
            # Fresh approximately balanced dynamic assignment across all 20 conditions for this epoch
            pair_pool = self._generate_balanced_pairs()
        else:
            pair_pool = copy.deepcopy(self.pairs)
          
        # Shuffle pairs order
        random.shuffle(pair_pool)
       
        # Lookup if already used in epoch
        pairs_epoch = set()   
        idx_batch = set()
 
        # buckets
        batches = []
        current_batch = []
         
        # counter
        break_counter = 0
        
        # progressbar
        pbar = tqdm()

        while True:
            pbar.update()
            if len(pair_pool) > 0:
                pair = pair_pool.pop(0)
                idx = pair[0]
                if idx not in idx_batch and pair not in pairs_epoch:
                    idx_batch.add(idx)
                    current_batch.append(pair)
                    pairs_epoch.add(pair)
                    break_counter = 0
                else:
                    # if pair fits not in batch and is not already used in epoch -> back to pool
                    if pair not in pairs_epoch:
                        pair_pool.append(pair)
                    break_counter += 1
                if break_counter >= 512:
                    break
            else:
                break

            if len(current_batch) >= self.shuffle_batch_size:
                # empty current_batch bucket to batches
                batches.extend(current_batch)
                idx_batch = set()
                current_batch = []
   
        pbar.close()
        
        # wait before closing progress bar
        time.sleep(0.3)
        
        self.samples = batches
        
        print("Original Length: {} - Length after Shuffle: {}".format(len(self.pairs), len(self.samples))) 
        print("Break Counter:", break_counter)
        print("Pairs left out of last batch to avoid creating noise:", len(self.pairs) - len(self.samples))
        print("First Element ID: {} - Last Element ID: {}".format(self.samples[0][0], self.samples[-1][0]))  


class U1652DatasetEval(Dataset):
    
    def __init__(self,
                 data_folder,
                 mode,
                 transforms=None,
                 sample_ids=None,
                 gallery_n=-1):
        super().__init__()
 
        self.data_dict = get_data(data_folder)

        # use only folders that exists for both gallery and query
        self.ids = list(self.data_dict.keys())
                
        self.transforms = transforms
        self.given_sample_ids = sample_ids
        self.images = []
        self.sample_ids = []
        self.mode = mode
        self.gallery_n = gallery_n

        for i, sample_id in enumerate(self.ids):
            for j, file in enumerate(self.data_dict[sample_id]["files"]):
                self.images.append("{}/{}".format(self.data_dict[sample_id]["path"],
                                                  file))
                self.sample_ids.append(sample_id) 

    def __getitem__(self, index):
        img_path = self.images[index]
        sample_id = self.sample_ids[index]
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # image transforms
        if self.transforms is not None:
            img = self.transforms(image=img)['image']
            
        label = int(sample_id)
        if self.given_sample_ids is not None:
            if sample_id not in self.given_sample_ids:
                label = -1
        
        return img, label

    def __len__(self):
        return len(self.images)
    
    def get_sample_ids(self):
        return set(self.sample_ids)


def get_transforms(img_size,
                   mean=[0.485, 0.456, 0.406],
                   std=[0.229, 0.224, 0.225],
                   drone_augment=True):
    
    val_transforms = A.Compose([A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
                                A.Normalize(mean, std),
                                ToTensorV2(),
                                ])

    train_sat_transforms = A.Compose([A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
                                      A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
                                      A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, always_apply=False, p=0.5),
                                      A.OneOf([
                                               A.AdvancedBlur(p=1.0),
                                               A.Sharpen(p=1.0),
                                              ], p=0.3),
                                      A.OneOf([
                                               A.GridDropout(ratio=0.4, p=1.0),
                                               A.CoarseDropout(max_holes=25,
                                                               max_height=int(0.2*img_size[0]),
                                                               max_width=int(0.2*img_size[0]),
                                                               min_holes=10,
                                                               min_height=int(0.1*img_size[0]),
                                                               min_width=int(0.1*img_size[0]),
                                                               p=1.0),
                                              ], p=0.3),
                                      A.RandomRotate90(p=1.0),
                                      A.Normalize(mean, std),
                                      ToTensorV2(),
                                      ])
    
    if drone_augment:
        train_drone_transforms = A.Compose([A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
                                            A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
                                            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, always_apply=False, p=0.5),
                                            A.OneOf([
                                                     A.AdvancedBlur(p=1.0),
                                                     A.Sharpen(p=1.0),
                                                  ], p=0.3),
                                            A.OneOf([
                                                     A.GridDropout(ratio=0.4, p=1.0),
                                                     A.CoarseDropout(max_holes=25,
                                                                     max_height=int(0.2*img_size[0]),
                                                                     max_width=int(0.2*img_size[0]),
                                                                     min_holes=10,
                                                                     min_height=int(0.1*img_size[0]),
                                                                     min_width=int(0.1*img_size[0]),
                                                                     p=1.0),
                                                  ], p=0.3),
                                            A.Normalize(mean, std),
                                            ToTensorV2(),
                                            ])
    else:
        train_drone_transforms = A.Compose([A.Resize(img_size[0], img_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
                                            A.Normalize(mean, std),
                                            ToTensorV2(),
                                            ])
    
    return val_transforms, train_sat_transforms, train_drone_transforms


def get_corrupted_transforms(img_size,
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]):
    """
    Convenience helper returning transforms for corrupted-training mode:
    - Satellite images keep standard training augmentations.
    - Drone images only get resize, normalize, and tensor conversion (no extra jitter/blur/dropout/compression).
    """
    return get_transforms(img_size, mean=mean, std=std, drone_augment=False)