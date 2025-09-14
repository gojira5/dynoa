from tqdm import tqdm
import torch
import csv
import os


def write_csv_header_if_needed(csv_path):
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_iou"])

def append_epoch_csv(csv_path, epoch, train_loss, val_loss, val_iou):
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val_iou:.6f}"])

def total_variation(x):
    # x in [0,1] prior probabilities (use sigmoid on logits)
    return torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :])) + \
           torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))

def train_one_epoch(loader, model, optimizer, loss_fn, device, tv_weight=0.0):
    model.train()
    loop = tqdm(loader, leave=False)
    running_loss = 0.0
    prior_grad_sum = 0.0
    prior_grad_count = 0
    tv_loss_sum = 0.0
    batch_count = 0
    prior_update_sum = 0.0
    prior_update_count = 0
    for data, targets in loop:
        data, targets = data.to(device), targets.to(device)

        # capture prior before step for update diagnostic
        prev_prior = None
        if hasattr(model, "prior_logits"):
            prev_prior = model.prior_logits.detach().clone()

        preds = model(data)
        base_loss = loss_fn(preds, targets)

        # Total-variation regularization on prior (prior in [0,1])
        tv_loss = 0.0
        if tv_weight and hasattr(model, "prior_logits"):
            prior_prob = torch.sigmoid(model.prior_logits)  # shape (1,1,H,W)
            tv = total_variation(prior_prob)
            tv_loss = tv_weight * tv
        loss = base_loss + tv_loss

        optimizer.zero_grad()
        loss.backward()

        # debug: capture prior grad norm after backward (may be None)
        g = 0.0
        if hasattr(model, "prior_logits") and model.prior_logits.grad is not None:
            g = float(model.prior_logits.grad.detach().norm().cpu().item())
            prior_grad_sum += g
            prior_grad_count += 1

        optimizer.step()

        # diagnostic: check how much prior_logits changed by optimizer.step
        if prev_prior is not None:
            delta = (model.prior_logits.detach() - prev_prior).norm().cpu().item()
            prior_update_sum += delta
            prior_update_count += 1

        running_loss += loss.item()
        if isinstance(tv_loss, torch.Tensor):
            tv_loss_sum += float(tv_loss.detach().cpu().item())
        batch_count += 1
        loop.set_postfix(loss=loss.item(), prior_grad=g, tv=float(tv_loss if isinstance(tv_loss, float) else tv_loss.detach().cpu().item()))
    avg_prior_grad = (prior_grad_sum / prior_grad_count) if prior_grad_count > 0 else 0.0
    avg_tv_loss = (tv_loss_sum / batch_count) if batch_count > 0 else 0.0
    avg_prior_update = (prior_update_sum / prior_update_count) if prior_update_count > 0 else 0.0
    return running_loss / max(1, len(loader)), avg_prior_grad, avg_tv_loss, avg_prior_update

def validate(loader, model, loss_fn, device):
    model.eval()
    val_loss = 0.0
    dice_score = 0.0
    iou_score = 0.0
    num_batches = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            val_loss += loss_fn(preds, y).item()
            preds_probs = torch.sigmoid(preds)
            preds_binary = (preds_probs > 0.5).float()
            inter = (preds_binary * y).sum()
            union = (preds_binary + y - preds_binary * y).sum()
            dice_score += (2 * inter) / ((preds_binary + y).sum() + 1e-8)
            iou_score += inter / (union + 1e-8)
            num_batches += 1
    val_loss /= max(1, num_batches)
    dice_score /= max(1, num_batches)
    iou_score /= max(1, num_batches)
    return val_loss, dice_score.item(), iou_score.item()
