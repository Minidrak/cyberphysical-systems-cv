import torch
import os
from tqdm import tqdm
from .losses import YOLOLoss
from .data import CustomDataset, collate_fn
from .metrics import compute_map, compute_precision_recall, compute_map_range
from torch.utils.data import DataLoader


def train_one_epoch(
    model, optimizer, dataloader, criterion, device, img_size=640, epoch=0
):
    model.train()
    total_loss = 0.0
    box_loss_sum = 0.0
    obj_loss_sum = 0.0
    cls_loss_sum = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
    for imgs, targets in pbar:
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        raw_outputs = model(imgs)
        loss, loss_parts = criterion(raw_outputs, targets, img_size)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        total_loss += loss.item()
        box_loss_sum += loss_parts[0].item()
        obj_loss_sum += loss_parts[1].item()
        cls_loss_sum += loss_parts[2].item()
        num_batches += 1

        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "box": f"{loss_parts[0].item():.4f}",
                "obj": f"{loss_parts[1].item():.4f}",
                "cls": f"{loss_parts[2].item():.4f}",
            }
        )

    avg_loss = total_loss / max(num_batches, 1)
    return {
        "loss": avg_loss,
        "box_loss": box_loss_sum / max(num_batches, 1),
        "obj_loss": obj_loss_sum / max(num_batches, 1),
        "cls_loss": cls_loss_sum / max(num_batches, 1),
    }


def validate(
    model,
    dataloader,
    criterion,
    device,
    img_size=640,
    num_classes=11,
    conf_thresh=0.25,
    compute_map50_95=False,
):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    all_preds = []
    all_gts = []

    with torch.no_grad():
        for imgs, targets in tqdm(dataloader, desc="Validating"):
            imgs = imgs.to(device)
            targets = targets.to(device)

            raw_outputs = model(imgs)
            loss, _ = criterion(raw_outputs, targets, img_size)
            total_loss += loss.item()
            num_batches += 1

            preds = model.decode_predictions(raw_outputs, conf_thresh=conf_thresh)
            all_preds.extend(preds)

            bs = imgs.shape[0]
            for b in range(bs):
                mask = targets[:, 0] == b
                gt = targets[mask]
                if gt.numel() > 0:
                    gt_cls = gt[:, 1].long().unsqueeze(1)
                    cx, cy, bw, bh = gt[:, 2], gt[:, 3], gt[:, 4], gt[:, 5]
                    x1 = (cx - bw / 2).unsqueeze(1)
                    y1 = (cy - bh / 2).unsqueeze(1)
                    x2 = (cx + bw / 2).unsqueeze(1)
                    y2 = (cy + bh / 2).unsqueeze(1)
                    gt_xyxy = torch.cat([x1, y1, x2, y2], dim=1)
                    all_gts.append(torch.cat([gt_cls.float(), gt_xyxy], dim=1))
                else:
                    all_gts.append(torch.zeros((0, 5), device=device))

    avg_loss = total_loss / max(num_batches, 1)

    n_pred_imgs = sum(1 for p in all_preds if p.numel() > 0)
    total_pred_boxes = sum(p.shape[0] for p in all_preds if p.numel() > 0)
    total_gt_boxes = sum(g.shape[0] for g in all_gts if g.numel() > 0)
    if total_pred_boxes > 0:
        all_pred_cat = torch.cat([p for p in all_preds if p.numel() > 0], dim=0)
        print(
            f"  [DEBUG] preds: {total_pred_boxes} boxes in {n_pred_imgs}/{len(all_preds)} imgs, "
            f"score=[{all_pred_cat[:, 4].min():.3f},{all_pred_cat[:, 4].max():.3f}], "
            f"cls={all_pred_cat[:, 5].unique().tolist()}"
        )
        print(f"  [DEBUG] pred xyxy sample: {all_pred_cat[:3, :4].tolist()}")
    else:
        print(f"  [DEBUG] 0 predictions pass conf_thresh={conf_thresh}")
    if total_gt_boxes > 0:
        all_gt_cat = torch.cat([g for g in all_gts if g.numel() > 0], dim=0)
        print(
            f"  [DEBUG] gts: {total_gt_boxes} boxes, cls={all_gt_cat[:, 0].unique().tolist()}"
        )
        print(f"  [DEBUG] gt xyxy sample: {all_gt_cat[:3, 1:].tolist()}")

    if len(all_preds) == len(all_gts) and len(all_preds) > 0:
        map50, ap_per_class = compute_map(all_preds, all_gts, num_classes, 0.5)
        if compute_map50_95:
            map_50_95 = compute_map_range(all_preds, all_gts, num_classes)
        else:
            map_50_95 = 0.0
        precision, recall = compute_precision_recall(
            all_preds, all_gts, num_classes, 0.5
        )
    else:
        map50 = 0.0
        map_50_95 = 0.0
        precision = 0.0
        recall = 0.0
        ap_per_class = {}

    return {
        "val_loss": avg_loss,
        "mAP50": map50,
        "mAP50-95": map_50_95,
        "precision": precision,
        "recall": recall,
        "ap_per_class": ap_per_class,
    }
