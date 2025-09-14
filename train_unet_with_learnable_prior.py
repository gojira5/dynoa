import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # allow duplicate OpenMP libs (Intel MKL + PyTorch)

import torch
import numpy as np
import cv2
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from datetime import datetime
import argparse
import torch.optim as optim
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, ConcatDataset
from unet_with_learnable_prior import UnetWithLearnablePrior as UnetPlus
from dy_dataloader import CustomDataset
from helper import append_epoch_csv, train_one_epoch, validate, write_csv_header_if_needed

# Note: All executable training logic is now inside main() so that importing this
# module (e.g. by DataLoader workers on Windows) does NOT start new processes recursively.

# --- 2. Helpers ---
def make_prior(img_size):
    temp = np.zeros((img_size, img_size), dtype=np.float32)
    for row_id in range(img_size):
        if row_id > 128:
            temp[row_id, :] = (row_id/img_size) 
    mean = temp.mean()
    std = temp.std()
    print(f"Initial Prior mean: {0.5-mean}, std: {std}")
    return temp

def overlay_mask(image, mask, color, alpha=0.5):
    overlay = image.copy()
    colored_mask = np.zeros_like(image, dtype=np.uint8)
    colored_mask[mask == 1] = color
    cv2.addWeighted(colored_mask, alpha, overlay, 1 - alpha, 0, overlay)
    return overlay

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def parse_args():
    p = argparse.ArgumentParser(description="Train U-Net model with a learnable spatial prior.")
    p.add_argument("--model_name", default="smp_unet")
    p.add_argument("--base_data_path", default="E:\\datasets\\sample_dataset", help="Root directory containing episode folders.")
    p.add_argument("--train_episodes", default="ep5,ep6,ep7,ep8,ep9,ep21", help="Comma-separated list of episode names for training.")
    p.add_argument("--val_episodes", default="ep1,ep2,ep3,ep4,ep20", help="Comma-separated list of episode names for validation.")
    p.add_argument("--img_size", type=int, default=384, help="Image size for training (height and width).")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--weight_path", default="E:\\python_code\\dynoa_working\\weights", help="Directory to save model weights.")
    p.add_argument("--pth_prefix", default="rgb_learnable_prior", help="Prefix for the saved model weights file.")
    p.add_argument("--stat_path", default="E:\\python_code\\dynoa_working\\loss_curves", help="Directory to save training stats and plots.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tv_weight", type=float, default=1e-2, help="Total variation weight for prior regularizer")
    p.add_argument("--num_workers", type=int, default=2, help="DataLoader workers (set 0 on Windows if spawn issues)")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (optional)")
    return p.parse_args()

def main():
    args = parse_args()

    # Optional reproducibility
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        # torch.backends.cudnn.deterministic = True  # uncomment for full determinism (slower)
        # torch.backends.cudnn.benchmark = False

    DEVICE = torch.device(args.device)
    train_eps = args.train_episodes.split(",")
    val_eps = args.val_episodes.split(",")
    IMG_SIZE = args.img_size

    soft_prior = make_prior(IMG_SIZE)
    model = UnetPlus(init_prior=soft_prior, image_size=IMG_SIZE).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.model_name.upper()} model params: {total_params/1e6:.2f}M")

    dice_loss = smp.losses.DiceLoss(mode='binary', from_logits=True)
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()
    def loss_fn(pred, target):
        return dice_loss(pred, target) + bce_loss(pred, target)

    prior_lr = 1e-2  # separate LR for global prior
    optimizer = optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "prior_logits" not in n]},
        {"params": [p for n, p in model.named_parameters() if "prior_logits" in n], "lr": prior_lr}
    ], lr=args.lr)
    print("Optimizer param groups sizes:", [len(g['params']) for g in optimizer.param_groups])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.7)

    # Data transforms
    train_transform = A.Compose([
        A.OneOf([
            A.Sequential([
                A.RandomCrop(height=int(0.7*IMG_SIZE), width=IMG_SIZE),
                A.Resize(IMG_SIZE, IMG_SIZE)
            ], p=0.5),
            A.Resize(IMG_SIZE, IMG_SIZE),
        ], p=1.0),
        A.Blur(blur_limit=(3,7), p=0.4),
        A.GaussNoise(p=0.3),
        A.OneOf([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            A.RandomGamma(gamma_limit=(80, 120)),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=15),
        ], p=0.8),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
        ToTensorV2(),
    ])
    val_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ])
    print("Train episodes:", train_eps, "Val episodes:", val_eps)

    # Build datasets / loaders
    train_datasets = [CustomDataset(os.path.join(args.base_data_path, ep, "metadata.csv"), transform=train_transform) for ep in train_eps]
    val_datasets = [CustomDataset(os.path.join(args.base_data_path, ep, "metadata.csv"), transform=val_transform) for ep in val_eps]
    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(val_datasets)

    # IMPORTANT: On Windows, multiprocessing requires this code path to be under __main__.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    ensure_dir(args.weight_path)
    ensure_dir(args.stat_path)
    csv_path = os.path.join(args.stat_path, f"loss_stat_{args.model_name}.csv")
    write_csv_header_if_needed(csv_path)
    best_val_loss = float("inf")
    weights_out = os.path.join(args.weight_path, f"{args.pth_prefix}_{args.model_name}.pth")

    train_losses, val_losses = [], []
    for epoch in range(1, args.epochs + 1):
        train_loss, avg_prior_grad, avg_tv_loss, avg_prior_update = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE, tv_weight=args.tv_weight)
        val_loss, val_dice, val_iou = validate(val_loader, model, loss_fn, DEVICE)
        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        append_epoch_csv(csv_path, epoch, train_loss, val_loss, val_iou)

        prior_tensor = model.learnable_prior.detach().cpu().squeeze().numpy()
        print(f"Epoch {epoch}: prior min/max/mean = {prior_tensor.min():.4f}/{prior_tensor.max():.4f}/{prior_tensor.mean():.4f}, avg_prior_grad={avg_prior_grad:.6e}, avg_tv_loss={avg_tv_loss:.6e}, avg_prior_update={avg_prior_update:.6e}, lr={optimizer.param_groups[0]['lr']:.2e}")

        if epoch % 3 == 0 or epoch == 1:
            prior_vis = (prior_tensor * 255.0).astype(np.uint8)
            prior_path = os.path.join(args.stat_path, f"rgb_visual_prior_cue_{epoch}.png")
            cv2.imwrite(prior_path, prior_vis)

        if (val_loss < best_val_loss) or (epoch % 10 == 0):
            best_val_loss = val_loss
            torch.save(model.state_dict(), weights_out)
            print(f"  -> Model saved to {weights_out} (val_loss: {best_val_loss:.4f})")
        ts = datetime.now().strftime("%H:%M")
        print(f"[{ts}] {args.model_name.upper()} EPOCH {epoch}/{args.epochs} | TRAIN_LOSS={train_loss:.4f} | VAL_LOSS={val_loss:.4f} | VAL_DICE={val_dice:.4f} | VAL_IOU={val_iou:.4f}")


if __name__ == "__main__":  # Required on Windows for multiprocessing DataLoader
    main()



