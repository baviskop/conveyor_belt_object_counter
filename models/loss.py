"""
YOLO11 Loss Functions.
- TaskAlignedAssigner: dynamic label assignment
- BboxLoss: CIoU + DFL loss for bounding box regression
- YOLOLoss: combined detection loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .yolo11 import make_anchors


def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=True, eps=1e-7):
    """
    Compute IoU and its variants between box1 and box2.
    
    Args:
        box1: (N, 4) or (4,)
        box2: (M, 4) or (4,)
        xywh: if True, boxes in [cx, cy, w, h] format, else [x1, y1, x2, y2]
    
    Returns:
        iou: IoU or its variant
    """
    if xywh:
        # Convert to xyxy
        b1_x1, b1_y1 = box1[..., 0] - box1[..., 2] / 2, box1[..., 1] - box1[..., 3] / 2
        b1_x2, b1_y2 = box1[..., 0] + box1[..., 2] / 2, box1[..., 1] + box1[..., 3] / 2
        b2_x1, b2_y1 = box2[..., 0] - box2[..., 2] / 2, box2[..., 1] - box2[..., 3] / 2
        b2_x2, b2_y2 = box2[..., 0] + box2[..., 2] / 2, box2[..., 1] + box2[..., 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]

    # Intersection
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

    # Union
    w1, h1 = (b1_x2 - b1_x1).clamp(0), (b1_y2 - b1_y1).clamp(0)
    w2, h2 = (b2_x2 - b2_x1).clamp(0), (b2_y2 - b2_y1).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps

    iou = inter / union

    if GIoU or DIoU or CIoU:
        # Convex (smallest enclosing box)
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps  # convex diagonal squared
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                     (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4  # center dist squared
            if CIoU:
                v = (4 / math.pi ** 2) * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))) ** 2
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)
            return iou - rho2 / c2  # DIoU
        c_area = cw * ch + eps
        return iou - (c_area - union) / c_area  # GIoU

    return iou


class TaskAlignedAssigner(nn.Module):
    """
    Task-Aligned Assigner for dynamic label assignment.
    
    Uses alignment metric = score^alpha * IoU^beta to select best anchor
    assignments for each ground truth box.
    """

    def __init__(self, topk=10, num_classes=6, alpha=0.5, beta=6.0, eps=1e-9):
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """
        Args:
            pd_scores: (B, num_anchors, nc) predicted class scores
            pd_bboxes: (B, num_anchors, 4) predicted bboxes (xyxy)
            anc_points: (num_anchors, 2) anchor center points
            gt_labels: (B, max_gt, 1) ground truth class labels
            gt_bboxes: (B, max_gt, 4) ground truth bboxes (xyxy)
            mask_gt: (B, max_gt, 1) valid GT mask
        
        Returns:
            target_labels: (B, num_anchors) assigned class labels
            target_bboxes: (B, num_anchors, 4) assigned target bboxes
            target_scores: (B, num_anchors, nc) soft target scores
            fg_mask: (B, num_anchors) foreground mask
            target_gt_idx: (B, num_anchors) assigned GT index
        """
        self.bs = pd_scores.shape[0]
        self.n_max_boxes = gt_bboxes.shape[1]

        if self.n_max_boxes == 0:
            device = gt_bboxes.device
            return (
                torch.full_like(pd_scores[..., 0], self.num_classes).long(),
                torch.zeros_like(pd_bboxes),
                torch.zeros_like(pd_scores),
                torch.zeros_like(pd_scores[..., 0]).bool(),
                torch.zeros_like(pd_scores[..., 0]).long(),
            )

        mask_pos, align_metric, overlaps = self.get_pos_mask(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
        )

        target_gt_idx, fg_mask, mask_pos = self.select_highest_overlaps(
            mask_pos, overlaps, self.n_max_boxes
        )

        # Assigned target
        target_labels, target_bboxes, target_scores = self.get_targets(
            gt_labels, gt_bboxes, target_gt_idx, fg_mask
        )

        # Normalize alignment metric
        align_metric *= mask_pos
        pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)
        pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)
        norm_align_metric = (align_metric * pos_overlaps / (pos_align_metrics + self.eps)).amax(-2)
        target_scores = target_scores * norm_align_metric.unsqueeze(-1)

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        """Get positive anchor mask using alignment metric."""
        # Alignment metric
        align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes)

        # Center prior: anchor must be inside GT bbox
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes)

        # Top-k selection
        mask_topk = self.select_topk_candidates(align_metric * mask_in_gts, topk_mask=mask_gt.expand(-1, -1, self.topk).bool())

        # Final mask
        mask_pos = mask_topk * mask_in_gts * mask_gt

        return mask_pos, align_metric, overlaps

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes):
        """Compute alignment metric and IoU between predictions and GTs."""
        ind = torch.zeros([2, self.bs, self.n_max_boxes], dtype=torch.long, device=gt_labels.device)
        ind[0] = torch.arange(end=self.bs, device=gt_labels.device).view(-1, 1).expand(-1, self.n_max_boxes)
        ind[1] = gt_labels.squeeze(-1).clamp(0, self.num_classes - 1)

        # Get score of predicted class matching GT class
        bbox_scores = pd_scores[ind[0], :, ind[1]]  # (B, max_gt, na)

        # Compute IoU
        # pd_bboxes: (B, na, 4), gt_bboxes: (B, max_gt, 4)
        overlaps = self._iou_calculation(pd_bboxes, gt_bboxes)

        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        return align_metric, overlaps

    def _iou_calculation(self, pd_bboxes, gt_bboxes):
        """Compute IoU between all predictions and all ground truths."""
        # pd_bboxes: (B, na, 4), gt_bboxes: (B, max_gt, 4)
        # Result: (B, max_gt, na)
        B = pd_bboxes.shape[0]
        na = pd_bboxes.shape[1]
        n_gt = gt_bboxes.shape[1]

        pd = pd_bboxes.unsqueeze(1).expand(-1, n_gt, -1, -1)  # (B, max_gt, na, 4)
        gt = gt_bboxes.unsqueeze(2).expand(-1, -1, na, -1)    # (B, max_gt, na, 4)

        x1 = torch.max(pd[..., 0], gt[..., 0])
        y1 = torch.max(pd[..., 1], gt[..., 1])
        x2 = torch.min(pd[..., 2], gt[..., 2])
        y2 = torch.min(pd[..., 3], gt[..., 3])

        inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
        area_pd = (pd[..., 2] - pd[..., 0]) * (pd[..., 3] - pd[..., 1])
        area_gt = (gt[..., 2] - gt[..., 0]) * (gt[..., 3] - gt[..., 1])
        union = area_pd + area_gt - inter + self.eps

        return inter / union  # (B, max_gt, na)

    def select_candidates_in_gts(self, anc_points, gt_bboxes):
        """Check which anchor centers fall inside GT bboxes."""
        # anc_points: (na, 2), gt_bboxes: (B, max_gt, 4)
        na = anc_points.shape[0]
        n_gt = gt_bboxes.shape[1]
        B = gt_bboxes.shape[0]

        lt = anc_points.view(1, 1, na, 2) - gt_bboxes[..., :2].view(B, n_gt, 1, 2)
        rb = gt_bboxes[..., 2:].view(B, n_gt, 1, 2) - anc_points.view(1, 1, na, 2)
        bbox_deltas = torch.cat((lt, rb), dim=-1)  # (B, max_gt, na, 4)
        return bbox_deltas.amin(dim=-1).gt_(self.eps)  # (B, max_gt, na) all positive

    def select_topk_candidates(self, metrics, topk_mask=None):
        """Select top-k anchors for each GT based on alignment metric."""
        # metrics: (B, max_gt, na)
        topk = min(self.topk, metrics.shape[-1])
        _, topk_idxs = metrics.topk(topk, dim=-1, largest=True)

        if topk_mask is None:
            topk_mask = (metrics.max(dim=-1, keepdim=True).values > self.eps).expand_as(topk_idxs)

        # Create mask
        count_tensor = torch.zeros(metrics.shape, dtype=torch.int8, device=metrics.device)
        ones = torch.ones_like(topk_idxs[:, :, :topk], dtype=torch.int8)
        for i in range(self.bs):
            count_tensor[i].scatter_(-1, topk_idxs[i], ones[i])
        count_tensor.masked_fill_(~topk_mask[:, :, :1].expand_as(count_tensor), 0)
        return count_tensor.to(metrics.dtype)

    def select_highest_overlaps(self, mask_pos, overlaps, n_max_boxes):
        """If an anchor is assigned to multiple GTs, select the one with highest IoU."""
        # mask_pos: (B, max_gt, na)
        fg_mask = mask_pos.sum(-2)  # (B, na)

        if fg_mask.max() > 1:
            mask_multi_gts = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max_boxes, -1)
            max_overlaps_idx = overlaps.argmax(1)  # (B, na)

            is_max_overlaps = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=mask_pos.device)
            is_max_overlaps.scatter_(1, max_overlaps_idx.unsqueeze(1), 1)

            mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos).float()
            fg_mask = mask_pos.sum(-2)

        target_gt_idx = mask_pos.argmax(-2)  # (B, na)
        return target_gt_idx, fg_mask, mask_pos

    def get_targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask):
        """Get assigned targets for each anchor."""
        # target_gt_idx: (B, na)
        batch_idx = torch.arange(self.bs, dtype=torch.long, device=gt_labels.device)
        batch_idx = batch_idx[..., None]  # (B, 1)

        target_gt_idx_expanded = target_gt_idx.long()

        # Assigned labels
        target_labels = gt_labels.squeeze(-1)[batch_idx, target_gt_idx_expanded]  # (B, na)
        target_labels = torch.where(fg_mask > 0, target_labels, torch.full_like(target_labels, self.num_classes))

        # Assigned bboxes
        target_bboxes = gt_bboxes[batch_idx, target_gt_idx_expanded]  # (B, na, 4)

        # Assigned scores (one-hot, weighted by alignment)
        target_scores = F.one_hot(target_labels.clamp(0, self.num_classes - 1), self.num_classes).float()
        target_scores *= fg_mask.unsqueeze(-1)

        return target_labels, target_bboxes, target_scores


class BboxLoss(nn.Module):
    """Bounding box loss: CIoU + DFL."""

    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        """
        Compute bbox loss.
        
        Args:
            pred_dist: (B, num_anchors, 4*reg_max) raw distribution predictions
            pred_bboxes: (B, num_anchors, 4) decoded bboxes
            anchor_points: (num_anchors, 2)
            target_bboxes: (B, num_anchors, 4) assigned GT bboxes
            target_scores: (B, num_anchors, nc) soft target scores
            target_scores_sum: scalar sum of target scores
            fg_mask: (B, num_anchors) foreground mask
        
        Returns:
            loss_iou: CIoU loss
            loss_dfl: DFL loss
        """
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)  # (num_fg, 1)

        # IoU loss (keep (num_fg, 1) shape to avoid N x N outer-product broadcasting)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou).unsqueeze(-1) * weight).sum() / target_scores_sum

        # DFL loss
        if self.reg_max > 1:
            target_ltrb = self._bbox2dist(anchor_points, target_bboxes, self.reg_max)
            # Average DFL across the 4 sides [l, t, r, b] -> (num_fg, 1) before weighting
            loss_dfl = self._df_loss(
                pred_dist[fg_mask].view(-1, self.reg_max),
                target_ltrb[fg_mask].view(-1)
            ).view(-1, 4).mean(-1, keepdim=True)
            loss_dfl = (loss_dfl * weight).sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl

    @staticmethod
    def _bbox2dist(anchor_points, target_bboxes, reg_max):
        """Convert target bboxes (xyxy) to distance format for DFL."""
        # anchor_points: (na, 2), target_bboxes: (B, na, 4)
        ap = anchor_points.unsqueeze(0)  # (1, na, 2)
        lt = ap - target_bboxes[..., :2]
        rb = target_bboxes[..., 2:] - ap
        return torch.cat((lt, rb), -1).clamp_(0, reg_max - 0.01)

    @staticmethod
    def _df_loss(pred_dist, target):
        """Distribution Focal Loss."""
        # pred_dist: (num_fg*4, reg_max), target: (num_fg*4,)
        tl = target.long()
        tr = tl + 1
        wl = tr.float() - target
        wr = 1 - wl

        return (
            F.cross_entropy(pred_dist, tl, reduction='none') * wl +
            F.cross_entropy(pred_dist, tr.clamp_(0, pred_dist.shape[1] - 1), reduction='none') * wr
        )  # (num_fg*4,)


class YOLOLoss(nn.Module):
    """
    Combined YOLO detection loss.
    
    Components:
      - Classification: BCE with logits
      - Bounding Box: CIoU + DFL
      - Dynamic label assignment via TaskAlignedAssigner
    """

    def __init__(self, nc=6, reg_max=16, strides=(8, 16, 32),
                 box_weight=7.5, cls_weight=0.5, dfl_weight=1.5):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.strides = strides
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight

        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.assigner = TaskAlignedAssigner(topk=10, num_classes=nc, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(reg_max)

    def forward(self, preds, targets):
        """
        Compute total loss.
        
        Args:
            preds: (cls_preds_list, reg_preds_list) from DetectionHead in training mode
                cls_preds_list: list of (B, nc, Hi, Wi) for each scale
                reg_preds_list: list of (B, 4*reg_max, Hi, Wi) for each scale
            targets: (N_total, 6) [batch_idx, class_id, cx, cy, w, h] normalized
        
        Returns:
            total_loss: scalar
            loss_items: (box_loss, cls_loss, dfl_loss) detached
        """
        cls_preds, reg_preds = preds
        device = cls_preds[0].device
        batch_size = cls_preds[0].shape[0]

        # Compute loss strictly in FP32 to prevent FP16 underflow/overflow under AMP autocast
        with torch.amp.autocast(device_type=device.type, enabled=False):
            cls_preds = [x.float() for x in cls_preds]
            reg_preds = [x.float() for x in reg_preds]
            targets = targets.float()
            dtype = torch.float32

            # Flatten predictions
            # cls: (B, nc, Hi*Wi) -> concat -> (B, total_anchors, nc)
            cls_cat = torch.cat([x.flatten(2) for x in cls_preds], 2).permute(0, 2, 1).contiguous()
            # reg: (B, 4*reg_max, Hi*Wi) -> concat -> (B, total_anchors, 4*reg_max)
            reg_cat = torch.cat([x.flatten(2) for x in reg_preds], 2).permute(0, 2, 1).contiguous()

            # Build feature list for anchor generation
            feats = list(reg_preds)

            # Generate anchors (grid space)
            anchor_points, stride_tensor = make_anchors(feats, self.strides, 0.5)

            # Decode predicted bboxes via DFL
            pred_dist = reg_cat
            if self.reg_max > 1:
                b, a, _ = reg_cat.shape
                pred_dist_activated = reg_cat.view(b, a, 4, self.reg_max).softmax(3)
                proj = torch.arange(self.reg_max, dtype=dtype, device=device)
                pred_ltrb = (pred_dist_activated * proj).sum(-1)  # (B, a, 4)
            else:
                pred_ltrb = reg_cat

            # Convert ltrb to xyxy boxes in pixel space
            ap = anchor_points.unsqueeze(0)  # (1, na, 2)
            st = stride_tensor.unsqueeze(0)  # (1, na, 1)
            lt = pred_ltrb[..., :2]
            rb = pred_ltrb[..., 2:]
            pred_bboxes = torch.cat(((ap - lt) * st, (ap + rb) * st), -1)  # (B, na, 4) xyxy

            # Prepare targets
            img_h = float(feats[0].shape[2] * self.strides[0])
            img_w = float(feats[0].shape[3] * self.strides[0])

            # Assigner expects both anchors and GT boxes in pixel space
            anchor_points_pixel = anchor_points * stride_tensor

            target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = self._preprocess_targets(
                targets, batch_size, anchor_points_pixel, stride_tensor, cls_cat, pred_bboxes, img_size=(img_h, img_w)
            )

            target_scores_sum = target_scores.sum().clamp(min=1.0)

            # Classification loss
            loss_cls = self.bce(cls_cat, target_scores).sum() / target_scores_sum

            # Box loss
            if fg_mask.sum() > 0:
                loss_iou, loss_dfl = self.bbox_loss(
                    pred_dist, pred_bboxes / st,
                    anchor_points, target_bboxes / st,
                    target_scores, target_scores_sum, fg_mask
                )
            else:
                loss_iou = torch.tensor(0.0, device=device)
                loss_dfl = torch.tensor(0.0, device=device)

            # Weight losses
            loss_box = loss_iou * self.box_weight
            loss_cls = loss_cls * self.cls_weight
            loss_dfl = loss_dfl * self.dfl_weight

            total_loss = (loss_box + loss_cls + loss_dfl) * batch_size

        return total_loss, torch.cat((
            loss_box.unsqueeze(0),
            loss_cls.unsqueeze(0),
            loss_dfl.unsqueeze(0)
        )).detach()

    def _preprocess_targets(self, targets, batch_size, anchor_points, stride_tensor, pd_scores, pd_bboxes, img_size=(640.0, 640.0)):
        """
        Convert target tensor to format needed by assigner.
        
        Args:
            targets: (N, 6) [batch_idx, class, cx, cy, w, h] normalized
        """
        device = pd_scores.device
        dtype = pd_scores.dtype
        na = anchor_points.shape[0]  # number of anchors
        if isinstance(img_size, (int, float)):
            img_h = img_w = float(img_size)
        else:
            img_h, img_w = float(img_size[0]), float(img_size[1])

        if targets.shape[0] == 0:
            return (
                torch.zeros((batch_size, na), dtype=torch.long, device=device),
                torch.zeros((batch_size, na, 4), dtype=dtype, device=device),
                torch.zeros((batch_size, na, self.nc), dtype=dtype, device=device),
                torch.zeros((batch_size, na), dtype=torch.bool, device=device),
                torch.zeros((batch_size, na), dtype=torch.long, device=device),
            )

        # Find max number of GT per image
        batch_idx = targets[:, 0].long()
        counts = torch.zeros(batch_size, dtype=torch.long, device=device)
        for i in range(batch_size):
            counts[i] = (batch_idx == i).sum()
        max_gt = int(counts.max())

        # Pad targets to (B, max_gt, 5) [class, cx, cy, w, h]
        gt_labels = torch.zeros(batch_size, max_gt, 1, dtype=torch.long, device=device)
        gt_bboxes = torch.zeros(batch_size, max_gt, 4, dtype=dtype, device=device)
        mask_gt = torch.zeros(batch_size, max_gt, 1, dtype=dtype, device=device)

        # Get image dimensions from stride (approximate - use stride-scaled coords)
        # We need to convert normalized xywh to pixel xyxy
        # The pred_bboxes are already in pixel coords
        # We need GT in same pixel space

        for i in range(batch_size):
            idx = (batch_idx == i)
            n = idx.sum()
            if n > 0:
                t = targets[idx]
                gt_labels[i, :n, 0] = t[:, 1].long()
                # Convert xywh (normalized) to xyxy (pixel) using feature map image size
                cx, cy, w, h = t[:, 2] * img_w, t[:, 3] * img_h, t[:, 4] * img_w, t[:, 5] * img_h
                gt_bboxes[i, :n, 0] = cx - w / 2  # x1
                gt_bboxes[i, :n, 1] = cy - h / 2  # y1
                gt_bboxes[i, :n, 2] = cx + w / 2  # x2
                gt_bboxes[i, :n, 3] = cy + h / 2  # y2
                mask_gt[i, :n] = 1

        # Run assigner
        return self.assigner(
            pd_scores.detach().sigmoid(),
            pd_bboxes.detach(),
            anchor_points,
            gt_labels,
            gt_bboxes,
            mask_gt
        )
