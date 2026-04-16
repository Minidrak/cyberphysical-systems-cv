import torch
import numpy as np
from collections import defaultdict


def compute_iou(box1, box2):
    x1 = torch.maximum(box1[..., 0], box2[..., 0])
    y1 = torch.maximum(box1[..., 1], box2[..., 1])
    x2 = torch.minimum(box1[..., 2], box2[..., 2])
    y2 = torch.minimum(box1[..., 3], box2[..., 3])

    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)

    area1 = (box1[..., 2] - box1[..., 0]) * (box1[..., 3] - box1[..., 1])
    area2 = (box2[..., 2] - box2[..., 0]) * (box2[..., 3] - box2[..., 1])
    union = area1 + area2 - inter + 1e-8

    return inter / union


def compute_ap(recall, precision):
    mrec = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([1.0]), precision, torch.tensor([0.0])])

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = torch.maximum(mpre[i], mpre[i + 1])

    idx = torch.where(mrec[1:] != mrec[:-1])[0]
    ap = torch.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return ap.item()


def compute_map(predictions, ground_truths, num_classes=11, iou_threshold=0.5):
    aps = []
    for cls in range(num_classes):
        cls_preds = []
        for b in range(len(predictions)):
            pred = predictions[b]
            if pred.numel() == 0:
                continue
            cls_mask = pred[:, 5] == cls
            cls_pred = pred[cls_mask]
            for j in range(cls_pred.shape[0]):
                cls_preds.append(
                    {
                        "image_id": b,
                        "bbox": cls_pred[j, :4].cpu(),
                        "score": cls_pred[j, 4].cpu().item(),
                    }
                )

        cls_gts = defaultdict(list)
        n_pos = 0
        for b in range(len(ground_truths)):
            gt = ground_truths[b]
            if gt.numel() == 0:
                continue
            cls_mask = gt[:, 0] == cls
            cls_gt = gt[cls_mask]
            for j in range(cls_gt.shape[0]):
                cls_gts[b].append(cls_gt[j, 1:5].cpu())
                n_pos += 1

        if n_pos == 0:
            continue

        cls_preds.sort(key=lambda x: x["score"], reverse=True)

        tp = torch.zeros(len(cls_preds))
        fp = torch.zeros(len(cls_preds))

        detected = defaultdict(set)

        for i, pred in enumerate(cls_preds):
            img_id = pred["image_id"]
            pred_box = pred["bbox"]

            if img_id not in cls_gts or len(cls_gts[img_id]) == 0:
                fp[i] = 1
                continue

            gt_boxes = torch.stack(cls_gts[img_id])
            ious = compute_iou(pred_box.unsqueeze(0), gt_boxes)
            max_iou_val, max_iou_idx = ious.max(dim=0)
            max_iou = max_iou_val.item()
            max_idx = max_iou_idx.item()

            if max_iou >= iou_threshold and max_idx not in detected[img_id]:
                tp[i] = 1
                detected[img_id].add(max_idx)
            else:
                fp[i] = 1

        tp_cum = torch.cumsum(tp, dim=0)
        fp_cum = torch.cumsum(fp, dim=0)

        recall = tp_cum / n_pos
        precision = tp_cum / (tp_cum + fp_cum + 1e-8)

        ap = compute_ap(recall, precision)
        aps.append(ap)

    if len(aps) == 0:
        return 0.0, {}
    mAP = np.mean(aps)
    return mAP, {i: ap for i, ap in enumerate(aps)}


def compute_precision_recall(
    predictions, ground_truths, num_classes=11, iou_threshold=0.5
):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls in range(num_classes):
        cls_gts = defaultdict(list)
        for b in range(len(ground_truths)):
            gt = ground_truths[b]
            if gt.numel() == 0:
                continue
            cls_mask = gt[:, 0] == cls
            for j in range(gt[cls_mask].shape[0]):
                cls_gts[b].append(gt[cls_mask][j, 1:5].cpu())

        detected = defaultdict(set)
        for b in range(len(predictions)):
            pred = predictions[b]
            if pred.numel() == 0:
                continue
            cls_mask = pred[:, 5] == cls
            cls_pred = pred[cls_mask]

            for j in range(cls_pred.shape[0]):
                pred_box = cls_pred[j, :4].cpu()
                if b not in cls_gts or len(cls_gts[b]) == 0:
                    total_fp += 1
                    continue
                gt_boxes = torch.stack(cls_gts[b])
                ious = compute_iou(pred_box.unsqueeze(0), gt_boxes)
                max_iou, max_idx = ious.max(dim=0)
                if (
                    max_iou.item() >= iou_threshold
                    and max_idx.item() not in detected[b]
                ):
                    total_tp += 1
                    detected[b].add(max_idx.item())
                else:
                    total_fp += 1

        for b in cls_gts:
            total_fn += len(cls_gts[b]) - len(detected[b])

    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)

    return precision, recall


def compute_map_range(predictions, ground_truths, num_classes=11):
    iou_thresholds = torch.arange(0.5, 0.96, 0.05)
    aps = []
    for t in iou_thresholds:
        mAP, _ = compute_map(predictions, ground_truths, num_classes, t.item())
        aps.append(mAP)
    return np.mean(aps)
