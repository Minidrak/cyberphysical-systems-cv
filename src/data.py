import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


YOLO_ANCHORS = torch.tensor(
    [
        [[10, 13], [16, 30], [33, 23]],
        [[30, 61], [62, 45], [59, 119]],
        [[116, 90], [156, 198], [373, 326]],
    ],
    dtype=torch.float32,
)

ANCHOR_STRIDES = [8, 16, 32]

CLASSES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "none",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
]

NUM_CLASSES = len(CLASSES)


class CustomDataset(Dataset):
    def __init__(self, img_dir, label_dir, img_size=640, transform=None, augment=False):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.img_size = img_size
        self.transform = transform
        self.augment = augment
        self.aug_pipeline = self._build_aug_pipeline() if augment else None

        self.img_files = sorted(
            [
                f
                for f in os.listdir(img_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
        )

    def _build_aug_pipeline(self):
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.7, hue=0.02, p=0.5
                ),
                A.RandomRotate90(p=0.1),
                A.Affine(
                    translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
                    scale=(0.7, 1.3),
                    rotate=(-5, 5),
                    p=0.3,
                ),
                A.Mosaic(p=0.0),
            ],
            bbox_params=A.BboxParams(
                format="yolo", label_fields=["class_labels"], min_visibility=0.1
            ),
        )

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(
            self.label_dir, os.path.splitext(img_name)[0] + ".txt"
        )

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        bboxes = []
        class_labels = []
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:5])
                        cx = max(0.0, min(1.0, cx))
                        cy = max(0.0, min(1.0, cy))
                        bw = max(0.0, min(1.0, bw))
                        bh = max(0.0, min(1.0, bh))
                        bboxes.append([cx, cy, bw, bh])
                        class_labels.append(cls_id)

        if self.aug_pipeline and len(bboxes) > 0:
            valid_bboxes = []
            valid_labels = []
            for i, (cx, cy, bw, bh) in enumerate(bboxes):
                x1 = cx - bw / 2
                y1 = cy - bh / 2
                x2 = cx + bw / 2
                y2 = cy + bh / 2
                x1 = max(0.0, min(1.0, x1))
                y1 = max(0.0, min(1.0, y1))
                x2 = max(0.0, min(1.0, x2))
                y2 = max(0.0, min(1.0, y2))
                if x2 - x1 > 0.001 and y2 - y1 > 0.001:
                    valid_bboxes.append(
                        [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
                    )
                    valid_labels.append(class_labels[i])
            if len(valid_bboxes) > 0:
                transformed = self.aug_pipeline(
                    image=img, bboxes=valid_bboxes, class_labels=valid_labels
                )
                img = transformed["image"]
                bboxes = transformed["bboxes"]
                class_labels = transformed["class_labels"]
            else:
                bboxes = []

        scale_x = self.img_size / w
        scale_y = self.img_size / h
        img_resized = cv2.resize(img, (self.img_size, self.img_size))

        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0

        targets = []
        for i, bbox in enumerate(bboxes):
            cx, cy, bw, bh = bbox
            abs_cx = cx * self.img_size
            abs_cy = cy * self.img_size
            abs_bw = bw * self.img_size
            abs_bh = bh * self.img_size
            targets.append([class_labels[i], abs_cx, abs_cy, abs_bw, abs_bh])

        if len(targets) == 0:
            targets = torch.zeros((0, 5), dtype=torch.float32)
        else:
            targets = torch.tensor(targets, dtype=torch.float32)

        return img_tensor, targets

    @staticmethod
    def collate_fn(batch):
        imgs = []
        targets = []
        for i, (img, tgt) in enumerate(batch):
            imgs.append(img)
            if tgt.numel() > 0:
                batch_idx = torch.full((tgt.shape[0], 1), i, dtype=torch.float32)
                targets.append(torch.cat([batch_idx, tgt], dim=1))
            else:
                targets.append(torch.zeros((0, 6), dtype=torch.float32))
        imgs = torch.stack(imgs, 0)
        targets = torch.cat(targets, 0)
        return imgs, targets


collate_fn = CustomDataset.collate_fn


def get_transforms(train=True):
    return None


def build_targets(targets, anchors, strides, img_size):
    device = targets.device
    anchors = anchors.to(device)

    bs = int(targets[:, 0].max().item()) + 1 if targets.numel() > 0 else 1
    num_scales = len(strides)
    num_anchors = anchors.shape[1]

    all_indices = []
    all_offsets = []
    all_tcls = []

    for s_idx, stride in enumerate(strides):
        grid_size = img_size // stride
        anchor_vec = anchors[s_idx]

        obj_i = targets[:, 0].long()
        cls_i = targets[:, 1].long()
        cx = targets[:, 2]
        cy = targets[:, 3]
        bw = targets[:, 4]
        bh = targets[:, 5]

        stride_t = torch.tensor(stride, dtype=torch.float32, device=device)
        gx = (cx / stride_t).long().clamp(0, grid_size - 1)
        gy = (cy / stride_t).long().clamp(0, grid_size - 1)

        gt_box_wh = torch.stack([bw, bh], dim=1)
        anchor_wh = anchor_vec.unsqueeze(0).repeat(gt_box_wh.shape[0], 1, 1)
        gt_exp = gt_box_wh.unsqueeze(1).expand_as(anchor_wh)

        r = gt_exp / (anchor_wh + 1e-8)
        ratio = torch.min(r, 1.0 / (r + 1e-8)).min(dim=-1)[0]

        best_anchor = ratio.argmax(dim=1)

        s_indices = []
        s_offsets = []
        s_tcls = []

        for b in range(bs):
            mask = obj_i == b
            if mask.sum() == 0:
                continue
            ba = best_anchor[mask]
            ggx = gx[mask]
            ggy = gy[mask]
            ccx = cx[mask]
            ccy = cy[mask]
            bbw = bw[mask]
            bbh = bh[mask]
            ccls = cls_i[mask]

            for a in range(num_anchors):
                amask = ba == a
                if amask.sum() == 0:
                    continue
                ax = ggx[amask]
                ay = ggy[amask]
                acx = ccx[amask]
                acy = ccy[amask]
                abw = bbw[amask]
                abh = bbh[amask]
                acls = ccls[amask]

                off_x = acx / stride_t - ax.float()
                off_y = acy / stride_t - ay.float()
                off_w = torch.log(abw / (anchor_vec[a, 0] + 1e-8) + 1e-8)
                off_h = torch.log(abh / (anchor_vec[a, 1] + 1e-8) + 1e-8)

                for k in range(ax.shape[0]):
                    s_indices.append([b, a, ay[k].item(), ax[k].item()])
                    s_offsets.append(
                        [
                            off_x[k].item(),
                            off_y[k].item(),
                            off_w[k].item(),
                            off_h[k].item(),
                        ]
                    )
                    s_tcls.append(acls[k].item())

        if len(s_indices) > 0:
            all_indices.append(torch.tensor(s_indices, dtype=torch.long, device=device))
            all_offsets.append(
                torch.tensor(s_offsets, dtype=torch.float32, device=device)
            )
            all_tcls.append(torch.tensor(s_tcls, dtype=torch.long, device=device))
        else:
            all_indices.append(torch.zeros((0, 4), dtype=torch.long, device=device))
            all_offsets.append(torch.zeros((0, 4), dtype=torch.float32, device=device))
            all_tcls.append(torch.zeros((0,), dtype=torch.long, device=device))

    return all_indices, all_offsets, all_tcls
