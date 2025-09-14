"""Inference demo for UnetWithLearnablePrior.

Shows 4 random images at a time (first row) and their predicted masks (second row).

Usage example:
	python image_demo.py --images_dir E:\datasets\sample_dataset\ep5\images \
		--weights E:\python_code\dynoa_working\weights\rgb_learnable_prior_smp_unet.pth \
		--img_size 384 --iters 5 --overlay_alpha 0.5

Press Ctrl+C to stop early. Each iteration samples a new random batch of 4 images.
"""

import os
import argparse
import random
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from unet_with_learnable_prior import UnetWithLearnablePrior


def load_and_preprocess(path: str, img_size: int):
	"""Load image (PNG/JPG). Returns (tensor[3,H,W], np_rgb[H,W,3])."""
	img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
	if img_bgr is None:
		raise FileNotFoundError(f"Failed to read image: {path}")
	img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
	if (img_rgb.shape[0] != img_size) or (img_rgb.shape[1] != img_size):
		img_rgb = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
	# To float [0,1]
	img_f = img_rgb.astype(np.float32) / 255.0
	# Normalize same as training: (x-0.5)/0.5
	img_f = (img_f - 0.5) / 0.5
	# HWC -> CHW tensor
	tensor = torch.from_numpy(img_f).permute(2, 0, 1)
	return tensor, img_rgb  # keep original rgb for display


def build_arg_parser():
	p = argparse.ArgumentParser(description="Inference demo for UnetWithLearnablePrior")
	p.add_argument('--images_dir', required=True, help='Directory containing input images (png/jpg).')
	p.add_argument('--weights', required=True, help='Path to model weights (.pth).')
	p.add_argument('--encoder_name', default='resnet34', help='Encoder name (must match training).')
	p.add_argument('--img_size', type=int, default=384, help='Model input image size.')
	p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
	p.add_argument('--batch_size', type=int, default=4, help='Number of images per panel (fixed at 4 for layout).')
	p.add_argument('--iters', type=int, default=3, help='How many random panels to show.')
	p.add_argument('--threshold', type=float, default=0.5, help='Probability threshold for binary mask.')
	p.add_argument('--seed', type=int, default=None, help='Random seed (optional).')
	p.add_argument('--show_probs', action='store_true', help='Show probability heatmaps instead of binary masks.')
	p.add_argument('--prior_weight', type=float, default=1.0, help='Prior weight used when constructing model (must match training).')
	p.add_argument('--overlay_alpha', type=float, default=0.5, help='Alpha for mask overlay (0=no overlay, 1=full mask).')
	p.add_argument('--overlay_color', type=str, default='0,255,0', help='Overlay color as R,G,B (e.g. 255,0,0 for red).')
	return p


def prepare_file_list(images_dir: str):
	exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
	files = [os.path.join(images_dir, f) for f in os.listdir(images_dir)
			 if os.path.splitext(f.lower())[1] in exts]
	if not files:
		raise RuntimeError(f"No image files found in {images_dir}")
	return files


def run_inference(args):
	if args.seed is not None:
		random.seed(args.seed)
		np.random.seed(args.seed)
		torch.manual_seed(args.seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(args.seed)

	device = torch.device(args.device)

	# Build model (image_size must match training prior spatial size)
	model = UnetWithLearnablePrior(
		encoder_name=args.encoder_name,
		encoder_weights=None,  # Not needed for inference (backbone weights loaded from state dict)
		in_channels=3,
		classes=1,
		image_size=args.img_size,
		prior_weight=args.prior_weight,
	).to(device)
	state = torch.load(args.weights, map_location=device)
	missing, unexpected = model.load_state_dict(state, strict=False)
	if missing or unexpected:
		print(f"[Warning] Missing keys: {missing}, Unexpected keys: {unexpected}")
	model.eval()

	file_list = prepare_file_list(args.images_dir)
	print(f"Loaded {len(file_list)} images from {args.images_dir}")

	batch_size = args.batch_size
	if batch_size != 4:
		print("[Info] For layout clarity, overriding batch_size to 4.")
		batch_size = 4

	# Parse overlay color
	color_parts = [c.strip() for c in args.overlay_color.split(',')]
	if len(color_parts) != 3 or not all(p.isdigit() for p in color_parts):
		print(f"[Warning] Invalid overlay_color '{args.overlay_color}', defaulting to 0,255,0")
		overlay_color = (0, 255, 0)
	else:
		overlay_color = tuple(int(p) for p in color_parts)

	try:
		for iter_idx in range(1, args.iters + 1):
			# Sample without replacement each iteration (can wrap if fewer than 4 remain)
			if len(file_list) >= batch_size:
				sample_paths = random.sample(file_list, batch_size)
			else:
				sample_paths = random.choices(file_list, k=batch_size)

			tensors = []
			orig_rgbs = []
			for p in sample_paths:
				t, rgb = load_and_preprocess(p, args.img_size)
				tensors.append(t)
				orig_rgbs.append(rgb)
			batch = torch.stack(tensors, dim=0).to(device)

			with torch.no_grad():
				logits = model(batch)  # (B,1,H,W)
				probs = torch.sigmoid(logits).cpu().numpy()  # (B,1,H,W)

			# Build figure 2 rows x 4 cols
			fig, axes = plt.subplots(2, 4, figsize=(12, 6))
			fig.suptitle(f"Inference Panel {iter_idx}")
			for i in range(4):
				# Row 0: input image
				axes[0, i].imshow(orig_rgbs[i])
				axes[0, i].set_title(os.path.basename(sample_paths[i])[:18])
				axes[0, i].axis('off')
				# Row 1: overlay or probability heatmap
				if args.show_probs:
					axes[1, i].imshow(probs[i, 0], cmap='viridis', vmin=0.0, vmax=1.0)
					axes[1, i].set_title('prob map')
				else:
					binary = (probs[i, 0] > args.threshold).astype(np.uint8)
					# Create overlay
					rgb = orig_rgbs[i].copy()
					mask_colored = np.zeros_like(rgb)
					mask_colored[binary == 1] = overlay_color
					alpha = max(0.0, min(1.0, args.overlay_alpha))
					overlay_img = cv2.addWeighted(mask_colored, alpha, rgb, 1 - alpha, 0)
					axes[1, i].imshow(overlay_img)
					axes[1, i].set_title(f'overlay > {args.threshold}')
				axes[1, i].axis('off')
			plt.tight_layout()
			plt.show()
	except KeyboardInterrupt:
		print("Interrupted by user.")


def main():
	parser = build_arg_parser()
	args = parser.parse_args()
	run_inference(args)


if __name__ == '__main__':
	main()