"""
Complete YOLO11 Training Pipeline for Conveyor Belt Object Detection.

Features:
- Custom ModelEMA (Exponential Moving Average)
- Mixed precision training with torch.cuda.amp
- Multi-phase learning rate schedule: 3-epoch linear warmup followed by cosine annealing
- Dynamic gradient accumulation up to an effective batch size of 64
- Best (mAP@0.5) and last model checkpointing to runs/ directory
- Real-time tqdm progress metrics (losses, instances, resolution)
- Comprehensive post-epoch validation with batched NMS, mAP@0.5, Precision, and Recall
- Training metric logging to CSV
"""

import os
import sys
import math
import time
import argparse
import csv
from copy import deepcopy
from typing import Dict, List, Tuple, Optional, Any

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Required model and utility imports
from models.yolo11 import build_yolo11
from models.loss import YOLOLoss
from utils import (
    YOLODataset, create_dataloader, non_max_suppression,
    scale_boxes, box_iou, xywh2xyxy, ap_per_class, ConfusionMatrix
)


class ModelEMA:
    """
    Exponential Moving Average (EMA) of model parameters.
    Keeps a moving average of weights to improve model generalization and validation mAP.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0):
        """
        Args:
            model: PyTorch model to track
            decay: Base exponential decay rate
            tau: Time constant for warmup decay scaling
        """
        self.ema = deepcopy(model).eval()
        self.decay = decay
        self.tau = tau
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model: nn.Module):
        """Update EMA parameters using current model parameters."""
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.copy_(v * d + (1.0 - d) * msd[k].detach())

    def update_attr(self, model: nn.Module, include=(), exclude=('process_group', 'reducer')):
        """Copy attributes from training model to EMA model."""
        for k, v in model.__dict__.items():
            if (len(include) and k not in include) or k.startswith('_') or k in exclude:
                continue
            setattr(self.ema, k, v)


def match_predictions(
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iouv: np.ndarray
) -> np.ndarray:
    """
    Match predictions to ground truth bounding boxes across multiple IoU thresholds.

    Args:
        pred_boxes: (N, 4) predicted xyxy coordinates
        pred_classes: (N,) predicted integer class IDs
        gt_boxes: (M, 4) ground truth xyxy coordinates
        gt_classes: (M,) ground truth integer class IDs
        iouv: (10,) IoU thresholds (e.g. 0.50 to 0.95)

    Returns:
        correct: (N, 10) boolean array of True Positives per threshold
    """
    num_preds = pred_boxes.shape[0]
    num_gts = gt_boxes.shape[0]
    correct = np.zeros((num_preds, len(iouv)), dtype=bool)

    if num_preds == 0 or num_gts == 0:
        return correct

    # Compute pairwise IoU between GT and predictions: shape (M, N)
    ious = box_iou(gt_boxes, pred_boxes)
    if isinstance(ious, torch.Tensor):
        ious = ious.cpu().numpy()

    # For each IoU threshold, match greedily by highest IoU
    for i, threshold in enumerate(iouv):
        same_class = gt_classes[:, None] == pred_classes[None, :]  # (M, N)
        valid_pairs = (ious >= threshold) & same_class

        gt_indices, det_indices = np.where(valid_pairs)
        if len(gt_indices) == 0:
            continue

        pair_ious = ious[gt_indices, det_indices]
        sort_order = np.argsort(-pair_ious)

        matched_gt = set()
        matched_det = set()
        for idx in sort_order:
            g = gt_indices[idx]
            d = det_indices[idx]
            if g not in matched_gt and d not in matched_det:
                matched_gt.add(g)
                matched_det.add(d)
                correct[d, i] = True
                if len(matched_gt) == num_gts or len(matched_det) == num_preds:
                    break

    return correct


class Trainer:
    """
    YOLO11 Model Trainer.
    Coordinates training, validation, optimization, scheduling, logging, and checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        nc: int = 6,
        names: Optional[Dict[int, str]] = None,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        lr0: float = 0.01,
        lrf: float = 0.01,
        momentum: float = 0.937,
        weight_decay: float = 5e-4,
        warmup_epochs: float = 3.0,
        warmup_momentum: float = 0.8,
        warmup_bias_lr: float = 0.1,
        save_dir: str = "runs",
        device: str = "auto"
    ):
        self.nc = nc
        self.names = names or {i: f"class_{i}" for i in range(nc)}
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.img_size = int(img_size)
        self.lr0 = float(lr0)
        self.lrf = float(lrf)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.warmup_epochs = float(warmup_epochs)
        self.warmup_momentum = float(warmup_momentum)
        self.warmup_bias_lr = float(warmup_bias_lr)
        self.save_dir = save_dir

        # Setup device (Auto-detect CUDA)
        if device == "auto" or device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"

        # Model and loss function
        self.model = model.to(self.device)
        self.loss_fn = YOLOLoss(nc=self.nc)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # Model EMA
        self.ema = ModelEMA(self.model)

        # Gradient accumulation to effective batch size of 64
        self.accumulate = max(round(64 / self.batch_size), 1)

        # Setup optimizer with weight decay parameter grouping
        g_decay, g_no_decay = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if len(param.shape) >= 2:
                g_decay.append(param)
            else:
                g_no_decay.append(param)

        self.optimizer = torch.optim.SGD(
            [
                {'params': g_decay, 'weight_decay': self.weight_decay},
                {'params': g_no_decay, 'weight_decay': 0.0}
            ],
            lr=self.lr0,
            momentum=self.warmup_momentum,
            nesterov=True
        )

        # Mixed precision GradScaler
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.cuda)

        # Setup output directories and log
        os.makedirs(self.save_dir, exist_ok=True)
        self.last_path = os.path.join(self.save_dir, "last.pt")
        self.best_path = os.path.join(self.save_dir, "best.pt")
        self.log_path = os.path.join(self.save_dir, "training_log.csv")
        self._init_csv_log()

        # Tracking state
        self.best_map50 = -1.0
        self.start_epoch = 0

    def _init_csv_log(self, reset: bool = True):
        """Initialize CSV log with standard metric headers."""
        if reset or not os.path.exists(self.log_path):
            with open(self.log_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "epoch", "box_loss", "cls_loss", "dfl_loss", "total_loss",
                    "precision", "recall", "mAP50", "mAP50_95", "lr"
                ])

    def _log_epoch_csv(self, epoch: int, losses: Tuple[float, float, float, float],
                       metrics: Tuple[float, float, float, float], lr: float):
        """Append one epoch results to training_log.csv."""
        box_l, cls_l, dfl_l, tot_l = losses
        p, r, map50, map50_95 = metrics
        with open(self.log_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                f"{box_l:.5f}", f"{cls_l:.5f}", f"{dfl_l:.5f}", f"{tot_l:.5f}",
                f"{p:.5f}", f"{r:.5f}", f"{map50:.5f}", f"{map50_95:.5f}",
                f"{lr:.6e}"
            ])

    def train_one_epoch(self, epoch: int) -> Tuple[float, float, float, float]:
        """
        Train for one epoch with warmup, mixed precision, and gradient accumulation.
        """
        self.model.train()
        nb = len(self.train_loader)
        nw = max(round(self.warmup_epochs * nb), 100)

        running_losses = torch.zeros(3, device=self.device)
        total_batches = 0

        self.optimizer.zero_grad()

        # tqdm progress bar
        pbar = tqdm(
            enumerate(self.train_loader),
            total=nb,
            desc=f"Epoch {epoch + 1:3d}/{self.epochs:3d}",
            ncols=125,
            leave=True
        )

        current_lr = self.lr0
        for i, batch in pbar:
            imgs, targets = batch[0], batch[1]
            ni = epoch * nb + i  # global iteration index

            # Warmup: first 3 epochs (linear warmup for lr and momentum)
            if ni <= nw:
                xi = [0, nw]
                for j, param_group in enumerate(self.optimizer.param_groups):
                    # Linear lr: 0 -> lr0 (or bias warmup)
                    param_group['lr'] = np.interp(ni, xi, [0.0, self.lr0])
                    param_group['momentum'] = np.interp(ni, xi, [self.warmup_momentum, self.momentum])
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                # Cosine Annealing decay: lr goes from lr0 to lr0 * lrf
                factor = ((1.0 + math.cos(epoch * math.pi / self.epochs)) / 2.0) * (1.0 - self.lrf) + self.lrf
                current_lr = self.lr0 * factor
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = current_lr
                    param_group['momentum'] = self.momentum

            imgs = imgs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            # Mixed precision forward pass
            with torch.amp.autocast(device_type=self.device.type, enabled=self.cuda):
                preds = self.model(imgs)
                total_loss, loss_items = self.loss_fn(preds, targets)
                scaled_loss = total_loss / self.accumulate

            if not torch.isfinite(total_loss):
                print(f"\n[Warning] Non-finite loss encountered at epoch {epoch + 1}, batch {i + 1}. Skipping step.")
                self.optimizer.zero_grad()
                continue

            # Mixed precision backward pass
            self.scaler.scale(scaled_loss).backward()

            # Gradient accumulation step with gradient clipping for stability
            if (i + 1) % self.accumulate == 0 or (i + 1) == nb:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                if self.ema:
                    self.ema.update(self.model)

            # Accumulate loss metrics
            running_losses += loss_items
            total_batches += 1

            # Update progress bar metrics
            box_loss_val = loss_items[0].item()
            cls_loss_val = loss_items[1].item()
            dfl_loss_val = loss_items[2].item()
            n_instances = targets.shape[0]
            img_h, img_w = imgs.shape[-2:]

            pbar.set_postfix({
                "box_loss": f"{box_loss_val:.4f}",
                "cls_loss": f"{cls_loss_val:.4f}",
                "dfl_loss": f"{dfl_loss_val:.4f}",
                "instances": f"{n_instances}",
                "img_size": f"{img_h}x{img_w}"
            })

        mean_losses = running_losses / max(total_batches, 1)
        mean_box = mean_losses[0].item()
        mean_cls = mean_losses[1].item()
        mean_dfl = mean_losses[2].item()
        mean_tot = mean_box + mean_cls + mean_dfl

        return mean_box, mean_cls, mean_dfl, mean_tot

    @torch.no_grad()
    def validate(
        self,
        model: Optional[nn.Module] = None,
        dataloader: Optional[DataLoader] = None,
        conf_thres: float = 0.001,
        iou_thres: float = 0.65
    ) -> Tuple[float, float, float, float]:
        """
        Validate model on validation set.
        Runs NMS and calculates Precision, Recall, mAP@0.5, and mAP@0.5:0.95.
        """
        val_model = model or (self.ema.ema if self.ema else self.model)
        val_loader = dataloader or self.val_loader

        val_model.eval()

        iouv = np.linspace(0.5, 0.95, 10)  # 10 IoU thresholds for mAP 0.5:0.95
        stats = []

        val_pbar = tqdm(val_loader, desc="Validating", ncols=100, leave=False)

        for batch in val_pbar:
            imgs, targets = batch[0], batch[1]
            imgs = imgs.to(self.device, non_blocking=True)
            # targets: (N, 6) [batch_idx, class_id, cx, cy, w, h] normalized

            preds = val_model(imgs)
            # Decode via NMS
            dets = non_max_suppression(preds, conf_thres=conf_thres, iou_thres=iou_thres)

            # Process batch per image
            for i, det in enumerate(dets):
                # Ground truth for image i
                gt_mask = (targets[:, 0] == i)
                gt = targets[gt_mask]

                if gt.shape[0] > 0:
                    gt_classes = gt[:, 1].cpu().numpy().astype(int)
                    # Convert normalized cx, cy, w, h to letterbox pixel coordinates
                    gt_boxes_xywh = gt[:, 2:6].clone()
                    gt_boxes_xyxy = xywh2xyxy(gt_boxes_xywh) * self.img_size
                    gt_boxes = gt_boxes_xyxy.cpu().numpy()
                else:
                    gt_classes = np.zeros(0, dtype=int)
                    gt_boxes = np.zeros((0, 4), dtype=np.float32)

                if det is None or len(det) == 0:
                    if len(gt_classes) > 0:
                        stats.append((
                            np.zeros((0, len(iouv)), dtype=bool),
                            np.zeros(0, dtype=np.float32),
                            np.zeros(0, dtype=int),
                            gt_classes
                        ))
                    continue

                pred_boxes = det[:, :4].cpu().numpy()
                pred_scores = det[:, 4].cpu().numpy()
                pred_classes = det[:, 5].cpu().numpy().astype(int)

                # Match detections to GT boxes
                correct = match_predictions(
                    pred_boxes=pred_boxes,
                    pred_classes=pred_classes,
                    gt_boxes=gt_boxes,
                    gt_classes=gt_classes,
                    iouv=iouv
                )

                stats.append((correct, pred_scores, pred_classes, gt_classes))

        # Compute metrics across all images
        if len(stats) == 0:
            return 0.0, 0.0, 0.0, 0.0

        all_correct = np.concatenate([s[0] for s in stats if len(s[0]) > 0], axis=0) if any(len(s[0]) > 0 for s in stats) else np.zeros((0, len(iouv)), dtype=bool)
        all_conf = np.concatenate([s[1] for s in stats if len(s[1]) > 0], axis=0) if any(len(s[1]) > 0 for s in stats) else np.zeros(0, dtype=np.float32)
        all_pred_cls = np.concatenate([s[2] for s in stats if len(s[2]) > 0], axis=0) if any(len(s[2]) > 0 for s in stats) else np.zeros(0, dtype=int)
        all_target_cls = np.concatenate([s[3] for s in stats if len(s[3]) > 0], axis=0) if any(len(s[3]) > 0 for s in stats) else np.zeros(0, dtype=int)

        if len(all_target_cls) == 0:
            return 0.0, 0.0, 0.0, 0.0

        p, r, ap50, ap50_95, unique_classes = ap_per_class(
            tp=all_correct,
            conf=all_conf,
            pred_cls=all_pred_cls,
            target_cls=all_target_cls
        )

        mean_p = float(p.mean()) if len(p) > 0 else 0.0
        mean_r = float(r.mean()) if len(r) > 0 else 0.0
        mean_map50 = float(ap50.mean()) if len(ap50) > 0 else 0.0
        mean_map50_95 = float(ap50_95.mean()) if len(ap50_95) > 0 else 0.0

        # Print detailed class evaluation table
        self._print_eval_table(unique_classes, p, r, ap50, ap50_95, mean_p, mean_r, mean_map50, mean_map50_95)

        return mean_p, mean_r, mean_map50, mean_map50_95

    def _print_eval_table(self, unique_classes, p, r, ap50, ap50_95, mp, mr, map50, map50_95):
        """Format and print class-by-class validation metrics table."""
        header = f"{'Class':<16} {'Precision':<10} {'Recall':<10} {'mAP@0.5':<10} {'mAP@0.5:0.95':<12}"
        separator = "-" * len(header)
        print("\n" + separator)
        print(header)
        print(separator)
        print(f"{'all':<16} {mp:<10.4f} {mr:<10.4f} {map50:<10.4f} {map50_95:<12.4f}")

        for idx, cls_id in enumerate(unique_classes):
            name = self.names.get(int(cls_id), f"Class {cls_id}")
            cls_p = p[idx] if idx < len(p) else 0.0
            cls_r = r[idx] if idx < len(r) else 0.0
            cls_ap50 = ap50[idx] if idx < len(ap50) else 0.0
            cls_ap50_95 = ap50_95[idx] if idx < len(ap50_95) else 0.0
            print(f"{name:<16} {cls_p:<10.4f} {cls_r:<10.4f} {cls_ap50:<10.4f} {cls_ap50_95:<12.4f}")
        print(separator + "\n")

    def save_checkpoint(self, epoch: int, metrics: Tuple[float, float, float, float], is_best: bool = False):
        """Save last.pt and best.pt checkpoints with full training metadata."""
        mp, mr, map50, map50_95 = metrics
        state_model = (self.ema.ema if self.ema else self.model)

        ckpt = {
            'epoch': epoch + 1,
            'best_map50': self.best_map50,
            'model_state_dict': state_model.state_dict(),
            'model': state_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'nc': self.nc,
            'names': self.names,
            'variant': getattr(self.model, 'variant', 's'),
            'metrics': {
                'precision': mp,
                'recall': mr,
                'map50': map50,
                'map50_95': map50_95
            }
        }

        torch.save(ckpt, self.last_path)

        if is_best:
            torch.save(ckpt, self.best_path)
            print(f"[Trainer] New best mAP@0.5: {map50:.4f}! Saved to {self.best_path}")

    def train(self):
        """Main training loop across all epochs."""
        print(f"\n[Trainer] Starting YOLO11 training for {self.epochs} epochs on device: {self.device}")
        print(f"[Trainer] Accumulating gradients over {self.accumulate} batches (effective batch size = {self.batch_size * self.accumulate})")
        print(f"[Trainer] Results and checkpoints will be saved to: {os.path.abspath(self.save_dir)}\n")

        start_time = time.time()
        last_epoch = self.start_epoch

        try:
            for epoch in range(self.start_epoch, self.epochs):
                last_epoch = epoch
                # 1. Train one epoch
                losses = self.train_one_epoch(epoch)
                box_l, cls_l, dfl_l, tot_l = losses

                # 2. Validate after epoch
                metrics = self.validate()
                mp, mr, map50, map50_95 = metrics

                current_lr = self.optimizer.param_groups[0]['lr']

                # 3. Save training log
                self._log_epoch_csv(epoch, losses, metrics, current_lr)

                # 4. Checkpoint saving
                is_best = map50 > self.best_map50
                if is_best:
                    self.best_map50 = map50

                self.save_checkpoint(epoch, metrics, is_best=is_best)

                print(
                    f"[Epoch {epoch + 1:3d}/{self.epochs}] "
                    f"Loss: {tot_l:.4f} (box: {box_l:.4f}, cls: {cls_l:.4f}, dfl: {dfl_l:.4f}) | "
                    f"mAP@0.5: {map50:.4f} | mAP@0.5:0.95: {map50_95:.4f} | "
                    f"P: {mp:.4f} | R: {mr:.4f} | lr: {current_lr:.6e}"
                )

            # Generate confusion matrix plot on best model after training finishes
            self._save_confusion_matrix()

        except KeyboardInterrupt:
            print("\n[Trainer] Training interrupted by user. Saving emergency checkpoint...")
            self.save_checkpoint(last_epoch, (0.0, 0.0, max(self.best_map50, 0.0), 0.0), is_best=False)

        total_time = time.time() - start_time
        print(f"\n[Trainer] Training complete in {total_time / 3600:.2f} hours ({total_time / 60:.1f} minutes).")
        print(f"[Trainer] Best mAP@0.5: {self.best_map50:.4f}")
        print(f"[Trainer] Checkpoints: {self.last_path} | {self.best_path}")
        print(f"[Trainer] Training log: {self.log_path}\n")

    @torch.no_grad()
    def _save_confusion_matrix(self, conf_thres: float = 0.25, iou_thres: float = 0.45):
        """Evaluate best/EMA weights and save confusion_matrix.png to save_dir."""
        eval_model = self.ema.ema if self.ema else self.model
        if os.path.exists(self.best_path):
            try:
                ckpt = torch.load(self.best_path, map_location=self.device, weights_only=False)
                state = ckpt.get("model_state_dict", ckpt.get("model"))
                if state:
                    eval_model.load_state_dict(state, strict=False)
            except Exception:
                pass
        eval_model.eval()

        cm = ConfusionMatrix(nc=self.nc, conf=conf_thres, iou_thres=iou_thres)
        for batch in self.val_loader:
            imgs, targets = batch[0].to(self.device, non_blocking=True), batch[1]
            preds = eval_model(imgs)
            dets = non_max_suppression(preds, conf_thres=conf_thres, iou_thres=0.6)
            for i, det in enumerate(dets):
                gt = targets[targets[:, 0] == i]
                if gt.shape[0] > 0:
                    gt_boxes = xywh2xyxy(gt[:, 2:6].clone()) * self.img_size
                    labels = torch.cat([gt[:, 1:2], gt_boxes], dim=1)
                else:
                    labels = None
                cm.process_batch(det, labels)

        cm_path = cm.plot(save_dir=self.save_dir, names=self.names)
        print(f"[Trainer] Confusion matrix saved to: {cm_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="YOLO11 Object Detection Training Pipeline")
    parser.add_argument("--data", type=str, default="data/dataset.yaml", help="Path to dataset YAML file")
    parser.add_argument("--variant", type=str, default="s", choices=["n", "s", "m", "l"], help="Model variant")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per step")
    parser.add_argument("--img-size", type=int, default=640, help="Input image size")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate multiplier (lr0 * lrf)")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Optimizer weight decay")
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="Warmup epoch duration")
    parser.add_argument("--warmup-momentum", type=float, default=0.8, help="Initial warmup momentum")
    parser.add_argument("--warmup-bias-lr", type=float, default=0.1, help="Initial warmup bias lr")
    parser.add_argument("--device", type=str, default="auto", help="Device to use ('auto', 'cuda', 'cpu')")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers count")
    parser.add_argument("--save-dir", type=str, default="runs", help="Output directory for checkpoints and logs")
    parser.add_argument("--weights", type=str, default="", help="Optional pretrained weights checkpoint path")
    return parser.parse_args()


def main():
    """Main execution block."""
    args = parse_args()

    # 1. Parse dataset.yaml with yaml
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Dataset config file not found: {args.data}")

    with open(args.data, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    base_path = data_cfg.get("path", ".")
    train_rel = data_cfg.get("train", "images/train")
    val_rel = data_cfg.get("val", "images/val")
    nc = int(data_cfg.get("nc", 6))
    names = data_cfg.get("names", {i: f"class_{i}" for i in range(nc)})

    # Resolve train and val image directories
    train_img_dir = os.path.normpath(os.path.join(base_path, train_rel))
    val_img_dir = os.path.normpath(os.path.join(base_path, val_rel))

    print(f"[Setup] Dataset: {args.data}")
    print(f"  Classes ({nc}): {names}")
    print(f"  Train directory: {train_img_dir}")
    print(f"  Val directory: {val_img_dir}")

    # 2. Build YOLO11s model with 6 classes
    device_str = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    print(f"[Setup] Building YOLO11{args.variant} with {nc} classes on {device_str}...")
    model = build_yolo11(variant=args.variant, nc=nc, device=device_str)
    model.variant = args.variant

    if args.weights and os.path.exists(args.weights):
        print(f"[Setup] Loading pretrained weights from {args.weights}...")
        model.load_pretrained(args.weights)

    model.info()

    # 3. Create train and val DataLoaders
    print("[Setup] Creating DataLoaders...")
    train_loader = create_dataloader(
        img_dir=train_img_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        augment=True,
        shuffle=True,
        num_workers=args.workers
    )

    val_loader = create_dataloader(
        img_dir=val_img_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        augment=False,
        shuffle=False,
        num_workers=args.workers
    )

    print(f"  Train batches: {len(train_loader)} (total samples: {len(train_loader.dataset)})")
    print(f"  Val batches: {len(val_loader)} (total samples: {len(val_loader.dataset)})")

    # 4. Create Trainer and run training
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        nc=nc,
        names=names,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=args.warmup_momentum,
        warmup_bias_lr=args.warmup_bias_lr,
        save_dir=args.save_dir,
        device=args.device
    )

    trainer.train()

    # 5. Print final results
    print("=" * 60)
    print("FINAL TRAINING RESULTS SUMMARY")
    print("=" * 60)
    print(f"Best Validation mAP@0.5: {trainer.best_map50:.4f}")
    print(f"Checkpoints saved to:    {trainer.save_dir}")
    print(f"Log saved to:            {trainer.log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
