import os
import time
import math
import shutil
import sys
import argparse
import torch
from dataclasses import dataclass
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from transformers import get_constant_schedule_with_warmup, get_polynomial_decay_schedule_with_warmup, get_cosine_schedule_with_warmup

from sample4geo.dataset.university import U1652DatasetEval, U1652DatasetTrain, get_transforms, resolve_corruption_roots
from sample4geo.utils import setup_system, Logger
from sample4geo.trainer import train
from sample4geo.evaluate.university import evaluate
from sample4geo.loss import InfoNCE
from sample4geo.model import TimmModel


@dataclass
class Configuration:
    
    # Model
    model: str = 'convnext_base.fb_in22k_ft_in1k_384'
    
    # Override model image size
    img_size: int = 384
    
    # Training 
    mixed_precision: bool = True
    custom_sampling: bool = True         # use custom sampling instead of random
    seed: int = 1
    epochs: int = 10                     # total fine-tuning epochs in schedule (extended to 10)
    start_epoch: int = 6                # epoch to resume/start training from (runs epochs 6-10)
    batch_size: int = 4                  # batch size per step (keep real_batch_size = 2 * batch_size)
    verbose: bool = True
    gpu_ids: tuple = (0,)                # GPU ids for training
    
    # Eval (disabled for this training run)
    batch_size_eval: int = 32
    eval_every_n_epoch: int = 0          # 0 = disabled
    normalize_features: bool = True
    eval_gallery_n: int = -1             # -1 for all or int

    # Optimizer 
    clip_grad: float = 100.              # None | float
    decay_exclue_bias: bool = False
    grad_checkpointing: bool = True      # Gradient Checkpointing (set True if VRAM is constrained)
    
    # Loss
    label_smoothing: float = 0.1
    
    # Learning Rate for Fine-Tuning (lower than from-scratch 0.001)
    lr: float = 1e-4                     # 1e-4 fine-tuning lr preserves pretrained features
    scheduler: str = "cosine"           # "polynomial" | "cosine" | "constant" | None
    warmup_epochs: float = 0.5
    lr_end: float = 1e-6                 # only for "polynomial"
    
    # Dataset & Paths
    dataset: str = 'U1652-D2S'           # Drone -> Satellite
    data_folder: str = "F:/University-1652-HF"
    query_folder_train: str = "F:/University-1652-HF/train/satellite"
    clean_drone_folder: str = "F:/University-1652-HF/train/drone"
    
    # Corrupted Training Configuration
    use_corruptions: bool = True
    corruptions: tuple = ('brightness', 'gaussian_noise', 'jpeg_compression', 'motion_blur')
    severities: tuple = (1, 2, 3, 4, 5)
    sample_mode: str = 'dynamic'         # 'dynamic': samples random (corruption, severity) per instance
    
    # Custom corruption roots (None uses automatic resolution across D: and F: drives)
    corruption_roots: dict = None
    
    # Augment Images
    prob_flip: float = 0.5              # horizontal flipping of sat and drone images
    
    # Savepath for fine-tuned checkpoints
    model_path: str = "./university_corrupted_finetuned"
    
    # Eval before training
    zero_shot: bool = False
    
    # Pretrained checkpoint to resume fine-tuning from (completed Epoch 5)
    checkpoint_start: str = (
        'university_corrupted_finetuned/'
        'convnext_base.fb_in22k_ft_in1k_384/'
        '20261007_160427/'
        'weights_e5.pth'
    )
  
    # set num_workers to 0 if on Windows
    num_workers: int = 0 if os.name == 'nt' else 4 
    
    # train on GPU if available
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu' 
    
    # for better performance
    cudnn_benchmark: bool = True
    
    # make cudnn deterministic
    cudnn_deterministic: bool = False


#-----------------------------------------------------------------------------#
# Path Setup Helper                                                           #
#-----------------------------------------------------------------------------#

def setup_paths(config: Configuration):
    # Ensure clean query training path exists
    if not os.path.exists(config.query_folder_train):
        candidates = [
            'F:/University-1652-HF/train/satellite',
            './data/University-1652-HF/train/satellite',
            'D:/Sample4Geo/Sample4Geo/data/University-1652-HF/train/satellite',
            './data/U1652/train/satellite',
            'F:/University-Release/train/satellite',
        ]
        for c in candidates:
            if os.path.exists(c):
                config.query_folder_train = c
                break

    # Ensure clean drone training path exists
    if not os.path.exists(config.clean_drone_folder):
        candidates = [
            'F:/University-1652-HF/train/drone',
            './data/University-1652-HF/train/drone',
            'D:/Sample4Geo/Sample4Geo/data/University-1652-HF/train/drone',
            './data/U1652/train/drone',
            'F:/University-Release/train/drone',
        ]
        for c in candidates:
            if os.path.exists(c):
                config.clean_drone_folder = c
                break

    # Resolve corruption roots across D: and F: locations
    if config.use_corruptions:
        config.corruption_roots = resolve_corruption_roots(config.corruption_roots)

    # Resolve checkpoint path if relative / moved
    if config.checkpoint_start is not None and not os.path.exists(config.checkpoint_start):
        candidates = [
            'university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261007_160427/weights_e5.pth',
            'D:/Sample4Geo/Sample4Geo/university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261007_160427/weights_e5.pth',
            './weights_e5.pth',
            'university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261005_115930/weights_e4.pth',
            'D:/Sample4Geo/Sample4Geo/university_corrupted_finetuned/convnext_base.fb_in22k_ft_in1k_384/20261005_115930/weights_e4.pth',
            './weights_e4.pth',
        ]
        for c in candidates:
            if os.path.exists(c):
                config.checkpoint_start = c
                break

    # Test evaluation disabled for this fine-tuning run
    config.query_folder_test = None
    config.gallery_folder_test = None


def validate_paths(config: Configuration):
    """
    Validates that clean training dataset folders and corrupted training roots exist.
    Stops immediately with a clear FileNotFoundError instead of silently creating an empty dataset.
    """
    # 1. Clean Satellite Query Folder
    if not os.path.exists(config.query_folder_train):
        raise FileNotFoundError(
            f"\n[DATASET ERROR] Clean satellite training folder does not exist:\n"
            f"  query_folder_train = '{config.query_folder_train}'\n"
            f"Please verify that the clean satellite dataset exists."
        )

    # 2. Clean Drone Gallery Folder
    if not os.path.exists(config.clean_drone_folder):
        raise FileNotFoundError(
            f"\n[DATASET ERROR] Clean drone training folder does not exist:\n"
            f"  clean_drone_folder = '{config.clean_drone_folder}'\n"
            f"Please verify that the clean drone dataset exists."
        )

    # 3. Corrupted Training Roots across D: and F: locations
    if config.use_corruptions:
        roots = config.corruption_roots or resolve_corruption_roots(config.corruption_roots)
        missing_roots = {}
        for corr in config.corruptions:
            root = roots.get(corr)
            if not root or not os.path.exists(root):
                missing_roots[corr] = root
        if missing_roots:
            details = "\n".join([f"  - {c}: {r}" for c, r in missing_roots.items()])
            raise FileNotFoundError(
                f"\n[DATASET ERROR] Missing corrupted training roots across D: and F: locations:\n"
                f"{details}\n"
                f"Please ensure all required corruptions exist."
            )
        config.corruption_roots = roots

    # 4. Starting Checkpoint
    if config.checkpoint_start is not None and not os.path.exists(config.checkpoint_start):
        raise FileNotFoundError(
            f"\n[CHECKPOINT ERROR] Resume checkpoint not found:\n"
            f"  checkpoint_start = '{config.checkpoint_start}'\n"
            f"Please verify that the checkpoint file exists."
        )


def parse_cli_args(config: Configuration):
    parser = argparse.ArgumentParser(description="Sample4Geo Fine-Tuning on 4 Offline Corruptions x 5 Severities")
    parser.add_argument('--epochs', type=int, default=config.epochs, help=f'Number of fine-tuning epochs (default: {config.epochs})')
    parser.add_argument('--start-epoch', type=int, default=config.start_epoch, help=f'Epoch to start/resume training from (default: {config.start_epoch})')
    parser.add_argument('--batch-size', type=int, default=config.batch_size, help=f'Batch size (default: {config.batch_size})')
    parser.add_argument('--lr', type=float, default=config.lr, help=f'Learning rate (default: {config.lr})')
    parser.add_argument('--checkpoint', type=str, default=config.checkpoint_start, help='Path to starting pretrained checkpoint')
    parser.add_argument('--sample-mode', type=str, default=config.sample_mode, choices=['dynamic', 'epoch', 'all'], help='Corruption sampling mode')
    parser.add_argument('--model-path', type=str, default=config.model_path, help='Output save directory for checkpoints')
    parser.add_argument('--zero-shot', action='store_true', help='Evaluate zero-shot performance before training')
    
    args, unknown = parser.parse_known_args()
    config.epochs = args.epochs
    config.start_epoch = args.start_epoch
    config.batch_size = args.batch_size
    config.lr = args.lr
    config.checkpoint_start = args.checkpoint
    config.sample_mode = args.sample_mode
    config.model_path = args.model_path
    if args.zero_shot:
        config.zero_shot = True
    setup_paths(config)
    return config


#-----------------------------------------------------------------------------#
# Train Config                                                                #
#-----------------------------------------------------------------------------#

config = Configuration()
setup_paths(config)


if __name__ == '__main__':
    config = parse_cli_args(config)
    validate_paths(config)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_save_dir = os.path.join(config.model_path, config.model, timestamp)
    os.makedirs(model_save_dir, exist_ok=True)
    
    # Save training script snapshot
    shutil.copyfile(__file__, os.path.join(model_save_dir, "train_corrupted.py"))

    # Redirect print to both console and log file
    sys.stdout = Logger(os.path.join(model_save_dir, 'log.txt'))

    setup_system(seed=config.seed,
                 cudnn_benchmark=config.cudnn_benchmark,
                 cudnn_deterministic=config.cudnn_deterministic)

    print("=" * 80)
    print(" SAMPLE4GEO FINE-TUNING PIPELINE: 4 CORRUPTIONS x 5 SEVERITIES")
    print("=" * 80)
    print(f"Model:                   {config.model}")
    print(f"Pretrained Checkpoint:   {config.checkpoint_start}")
    print(f"Clean Satellite Query:   {config.query_folder_train}")
    print(f"Clean Drone Gallery:     {config.clean_drone_folder}")
    print(f"Corruptions:             {config.corruptions}")
    print(f"Severities:              {config.severities}")
    print(f"Corruption Roots:        {config.corruption_roots}")
    print(f"Sampling Mode:           {config.sample_mode}")
    print(f"Start Epoch:             {config.start_epoch}")
    print(f"Total Epochs:            {config.epochs}")
    print(f"Batch Size:              {config.batch_size}")
    print(f"Learning Rate:           {config.lr}")
    print(f"Device:                  {config.device}")
    print(f"Output Directory:        {model_save_dir}")
    print("=" * 80)

    #-----------------------------------------------------------------------------#
    # Model                                                                       #
    #-----------------------------------------------------------------------------#
    print("\nInitializing model...")
    model = TimmModel(config.model,
                      pretrained=True,
                      img_size=config.img_size)
                          
    data_config = model.get_config()
    print("Model Data Config:", data_config)
    mean = data_config["mean"]
    std = data_config["std"]
    img_size = (config.img_size, config.img_size)
    
    # Activate gradient checkpointing if configured
    if config.grad_checkpointing:
        model.set_grad_checkpointing(True)
    
    # Load Pretrained Checkpoint for Fine-Tuning
    if config.checkpoint_start is not None and os.path.exists(config.checkpoint_start):
        print("\nLoading checkpoint for fine-tuning from:", config.checkpoint_start)
        model_state_dict = torch.load(config.checkpoint_start, map_location=torch.device('cpu'))
        if any(k.startswith('module.') for k in model_state_dict.keys()):
            model_state_dict = {k.replace('module.', '', 1): v for k, v in model_state_dict.items()}
        model.load_state_dict(model_state_dict, strict=False)
        print("Checkpoint loaded successfully!")
    elif config.checkpoint_start is not None:
        print(f"\n[WARNING] Checkpoint path not found: {config.checkpoint_start}")
        print("Starting training from default backbone weights.")

    # Data parallel if multiple GPUs specified
    print("GPUs available:", torch.cuda.device_count())  
    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)
            
    # Model to device   
    model = model.to(config.device)

    print("\nImage Size Query:", img_size)
    print("Image Size Ground:", img_size)
    print("Mean: {}".format(mean))
    print("Std:  {}\n".format(std)) 

    #-----------------------------------------------------------------------------#
    # DataLoader                                                                  #
    #-----------------------------------------------------------------------------#
    print("Configuring Transforms and DataLoader...")
    # Transforms: satellite keeps training augmentations; corrupted drone gallery has
    # only resize, normalize, and tensor conversion (extra blur/jitter/compression/dropout stripped)
    val_transforms, train_sat_transforms, train_drone_transforms = get_transforms(
        img_size, mean=mean, std=std, drone_augment=False
    )

    # Corrupted Multi-Source Train Dataset
    train_dataset = U1652DatasetTrain(
        query_folder=config.query_folder_train,
        gallery_folder=config.clean_drone_folder,
        transforms_query=train_sat_transforms,
        transforms_gallery=train_drone_transforms,
        prob_flip=config.prob_flip,
        shuffle_batch_size=config.batch_size,
        use_corruptions=config.use_corruptions,
        corruptions=config.corruptions,
        severities=config.severities,
        corruption_roots=config.corruption_roots,
        sample_mode=config.sample_mode,
        clean_drone_folder=config.clean_drone_folder,
    )

    if len(train_dataset) == 0 or len(train_dataset.ids) == 0:
        raise ValueError(
            f"\n[DATASET ERROR] Train dataset is empty (0 instances, {len(train_dataset.ids)} matched building IDs)!\n"
            f"  query_folder_train = '{config.query_folder_train}'\n"
            f"  clean_drone_folder = '{config.clean_drone_folder}'\n"
            f"Please verify that matching building IDs exist between satellite and drone folders."
        )
    
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=config.batch_size,
                                  num_workers=config.num_workers,
                                  shuffle=not config.custom_sampling,
                                  pin_memory=True)

    print(f"Train Dataset loaded: {len(train_dataset)} instances across {len(train_dataset.ids)} matched building IDs.")

    # Evaluation Dataloaders (disabled for this training run)
    has_test_set = False

    if has_test_set:
        print("\nLoading Evaluation Test Set:")
        print(f"  Query Test:   {config.query_folder_test}")
        print(f"  Gallery Test: {config.gallery_folder_test}")

        query_dataset_test = U1652DatasetEval(
            data_folder=config.query_folder_test,
            mode="query",
            transforms=val_transforms,
        )
        query_dataloader_test = DataLoader(
            query_dataset_test,
            batch_size=config.batch_size_eval,
            num_workers=config.num_workers,
            shuffle=False,
            pin_memory=True
        )

        gallery_dataset_test = U1652DatasetEval(
            data_folder=config.gallery_folder_test,
            mode="gallery",
            transforms=val_transforms,
            sample_ids=query_dataset_test.get_sample_ids(),
            gallery_n=config.eval_gallery_n,
        )
        gallery_dataloader_test = DataLoader(
            gallery_dataset_test,
            batch_size=config.batch_size_eval,
            num_workers=config.num_workers,
            shuffle=False,
            pin_memory=True
        )
        print(f"Test Queries: {len(query_dataset_test)}, Test Galleries: {len(gallery_dataset_test)}")
    else:
        print("\n[INFO] Test dataset paths not found or not configured; periodic validation will be skipped.")
        query_dataloader_test = None
        gallery_dataloader_test = None

    #-----------------------------------------------------------------------------#
    # Loss                                                                        #
    #-----------------------------------------------------------------------------#
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    loss_function = InfoNCE(loss_function=loss_fn, device=config.device)

    if config.mixed_precision:
        scaler = GradScaler(init_scale=2.**10)
    else:
        scaler = None
        
    #-----------------------------------------------------------------------------#
    # Optimizer                                                                   #
    #-----------------------------------------------------------------------------#
    if config.decay_exclue_bias:
        param_optimizer = list(model.named_parameters())
        no_decay = ["bias", "LayerNorm.bias"]
        optimizer_parameters = [
            {
                "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01,
            },
            {
                "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=config.lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    #-----------------------------------------------------------------------------#
    # Scheduler                                                                   #
    #-----------------------------------------------------------------------------#
    train_steps = len(train_dataloader) * config.epochs
    warmup_steps = int(len(train_dataloader) * config.warmup_epochs)
    step_offset = (config.start_epoch - 1) * len(train_dataloader)
       
    if config.scheduler == "polynomial":
        print("\nScheduler: polynomial - max LR: {} - end LR: {}".format(config.lr, config.lr_end))
        def lr_lambda(step: int):
            current_step = step + step_offset
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            elif current_step > train_steps:
                return float(config.lr_end) / float(config.lr)
            progress = float(current_step - warmup_steps) / float(max(1, train_steps - warmup_steps))
            return ((1.0 - progress) ** 1.5) * (1.0 - float(config.lr_end) / float(config.lr)) + float(config.lr_end) / float(config.lr)
        scheduler = LambdaLR(optimizer, lr_lambda)
    elif config.scheduler == "cosine":
        print("\nScheduler: cosine - max LR: {}".format(config.lr))
        def lr_lambda(step: int):
            current_step = step + step_offset
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, train_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        scheduler = LambdaLR(optimizer, lr_lambda)
    elif config.scheduler == "constant":
        print("\nScheduler: constant - max LR: {}".format(config.lr))
        def lr_lambda(step: int):
            current_step = step + step_offset
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return 1.0
        scheduler = LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None
        
    print("Warmup Epochs: {} - Warmup Steps: {}".format(str(config.warmup_epochs).ljust(2), warmup_steps))
    print("Train Epochs:  {} - Train Steps:  {}".format(config.epochs, train_steps))

    if scheduler is not None:
        print(f"\nResuming at epoch {config.start_epoch}: schedule step offset = {step_offset}/{train_steps}")
        print(f"Starting LR for Epoch {config.start_epoch}: {optimizer.param_groups[0]['lr']:.8f}")
        steps_per_epoch = len(train_dataloader)
        print("Scheduled LR per epoch (start -> end):")
        for ep in range(config.start_epoch, config.epochs + 1):
            ep_start_step = (ep - 1) * steps_per_epoch
            ep_end_step = ep * steps_per_epoch
            start_lr = config.lr * lr_lambda(ep_start_step - step_offset)
            end_lr = config.lr * lr_lambda(ep_end_step - step_offset)
            print(f"  Epoch {ep:2d}: start LR = {start_lr:.8f} (step {ep_start_step}) -> end LR = {end_lr:.8f} (step {ep_end_step})")

    #-----------------------------------------------------------------------------#
    # Zero Shot Evaluation                                                        #
    #-----------------------------------------------------------------------------#
    if config.zero_shot and has_test_set:
        print("\n{}[{}]{}".format(30 * "-", "Zero Shot Pre-Training Evaluation", 30 * "-"))  
        r1_test = evaluate(config=config,
                           model=model,
                           query_loader=query_dataloader_test,
                           gallery_loader=gallery_dataloader_test, 
                           ranks=[1, 5, 10],
                           step_size=1000,
                           cleanup=True)
                
    #-----------------------------------------------------------------------------#
    # Initial Custom Shuffle                                                      #
    #-----------------------------------------------------------------------------#            
    if config.custom_sampling:
        train_dataloader.dataset.shuffle()
            
    #-----------------------------------------------------------------------------#
    # Fine-Tuning Loop                                                            #
    #-----------------------------------------------------------------------------#
    best_score = 0.0

    print("\n" + "=" * 80)
    print(" READY TO TRAIN. (Run script directly to start fine-tuning)")
    print("=" * 80)
    
    for epoch in range(config.start_epoch, config.epochs + 1):
        print("\n{}[Epoch: {}/{}_{}]{}".format(30 * "-", epoch, config.epochs, timestamp, 30 * "-"))
        epoch_start_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{config.epochs} Starting LR: {epoch_start_lr:.8f}")
        
        train_loss = train(config,
                           model,
                           dataloader=train_dataloader,
                           loss_function=loss_function,
                           optimizer=optimizer,
                           scheduler=scheduler,
                           scaler=scaler)
        
        print("Epoch: {}, Train Loss = {:.4f}, Start LR = {:.8f}, End LR = {:.8f}".format(
            epoch, train_loss, epoch_start_lr, optimizer.param_groups[0]['lr']
        ))
        
        # Save checkpoint for epochs 6–10
        save_path = os.path.join(model_save_dir, f'weights_e{epoch}.pth')
        if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
            torch.save(model.module.state_dict(), save_path)
        else:
            torch.save(model.state_dict(), save_path)
        print(f"Saved epoch {epoch} checkpoint to {save_path}")

        # Periodic Evaluation
        if has_test_set and ((epoch % config.eval_every_n_epoch == 0 and epoch != 0) or epoch == config.epochs):
            print("\n{}[{}]{}".format(30 * "-", "Evaluate", 30 * "-"))
            r1_test = evaluate(config=config,
                               model=model,
                               query_loader=query_dataloader_test,
                               gallery_loader=gallery_dataloader_test, 
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True)
                
            if r1_test > best_score:
                best_score = r1_test
                save_path_best = os.path.join(model_save_dir, f'weights_best_e{epoch}_{r1_test:.4f}.pth')
                if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
                    torch.save(model.module.state_dict(), save_path_best)
                else:
                    torch.save(model.state_dict(), save_path_best)
                print(f"Saved new best model checkpoint to {save_path_best}")

        # Reshuffle for next epoch
        if config.custom_sampling and epoch < config.epochs:
            train_dataloader.dataset.shuffle()
                
    final_save_path = os.path.join(model_save_dir, 'weights_end.pth')
    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        torch.save(model.module.state_dict(), final_save_path)
    else:
        torch.save(model.state_dict(), final_save_path)
    print(f"\nFine-tuning completed successfully! Final weights saved to {final_save_path}")
