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
    model, dataloader, criterion, device, img_size=640, num_classes=11, conf_thresh=0.05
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
                    gt_bbox = gt[:, 2:6]
                    all_gts.append(torch.cat([gt_cls.float(), gt_bbox], dim=1))
                else:
                    all_gts.append(torch.zeros((0, 5), device=device))

    avg_loss = total_loss / max(num_batches, 1)

    if len(all_preds) == len(all_gts) and len(all_preds) > 0:
        map50, ap_per_class = compute_map(all_preds, all_gts, num_classes, 0.5)
        map_50_95 = compute_map_range(all_preds, all_gts, num_classes)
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
