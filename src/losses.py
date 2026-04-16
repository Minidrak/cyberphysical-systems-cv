import torch
import torch.nn as nn
import torch.nn.functional as F


class YOLOLoss(nn.Module):
    def __init__(
        self,
        num_classes=11,
        anchors=None,
        strides=None,
        box_gain=7.5,
        cls_gain=0.5,
        obj_gain=1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.obj_gain = obj_gain

        if anchors is None:
            from .data import YOLO_ANCHORS

            anchors = YOLO_ANCHORS
        if strides is None:
            strides = [8.0, 16.0, 32.0]

        self.register_buffer("anchors", anchors)
        self.register_buffer("strides", torch.tensor(strides))
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.obj_targets = []
        self.cls_targets = []

    def forward(self, predictions, targets, img_size=640):
        bs = predictions[0].shape[0]
        loss_box = torch.tensor(0.0, device=predictions[0].device)
        loss_obj = torch.tensor(0.0, device=predictions[0].device)
        loss_cls = torch.tensor(0.0, device=predictions[0].device)

        all_indices, all_offsets, all_tcls = self._build_targets(targets, img_size)

        for s_idx, pred in enumerate(predictions):
            stride = self.strides[s_idx].to(pred.device)
            anchor = self.anchors[s_idx].to(pred.device)
            na = anchor.shape[0]
            grid_size = img_size // int(stride.item())

            obj_target = torch.zeros(
                bs,
                na,
                grid_size,
                grid_size,
                1,
                device=pred.device,
                dtype=torch.float32,
            )
            cls_target = torch.zeros(
                bs,
                na,
                grid_size,
                grid_size,
                self.num_classes,
                device=pred.device,
                dtype=torch.float32,
            )

            pred_xy = pred[..., 0:2].sigmoid()
            pred_wh = pred[..., 2:4].exp()
            pred_obj = pred[..., 4:5]
            pred_cls = pred[..., 5:]

            indices = all_indices[s_idx]
            offsets = all_offsets[s_idx]
            tcls = all_tcls[s_idx]

            if indices.shape[0] > 0:
                b_idx = indices[:, 0]
                a_idx = indices[:, 1]
                gy_idx = indices[:, 2]
                gx_idx = indices[:, 3]

                px = pred_xy[b_idx, a_idx, gy_idx, gx_idx, 0]
                py = pred_xy[b_idx, a_idx, gy_idx, gx_idx, 1]
                pw = pred_wh[b_idx, a_idx, gy_idx, gx_idx, 0]
                ph = pred_wh[b_idx, a_idx, gy_idx, gx_idx, 1]

                anchor_w = anchor[a_idx, 0]
                anchor_h = anchor[a_idx, 1]

                pred_cx = (px * 2.0 - 0.5 + gx_idx.float()) * stride
                pred_cy = (py * 2.0 - 0.5 + gy_idx.float()) * stride
                pred_bw = pw * anchor_w
                pred_bh = ph * anchor_h

                gt_cx = (offsets[:, 0] + gx_idx.float()) * stride
                gt_cy = (offsets[:, 1] + gy_idx.float()) * stride
                gt_bw = offsets[:, 2].exp() * anchor_w
                gt_bh = offsets[:, 3].exp() * anchor_h

                ciou = self._ciou(
                    pred_cx,
                    pred_cy,
                    pred_bw,
                    pred_bh,
                    gt_cx,
                    gt_cy,
                    gt_bw,
                    gt_bh,
                )

                loss_box += (1.0 - ciou).mean() * self.box_gain

                obj_target[b_idx, a_idx, gy_idx, gx_idx, 0] = 1.0 - ciou.detach().clamp(
                    0, 1
                )

                for k in range(tcls.shape[0]):
                    cls_target[b_idx[k], a_idx[k], gy_idx[k], gx_idx[k], tcls[k]] = 1.0

            pos_mask = obj_target > 0.5
            n_pos = max(pos_mask.sum().item(), 1.0)
            n_neg = max((~pos_mask).sum().item(), 1.0)
            bce_all = self.bce(pred_obj, obj_target)
            loss_obj += (
                bce_all[pos_mask].sum() / n_pos + bce_all[~pos_mask].sum() / n_neg
            ) * self.obj_gain

            mask = obj_target.bool().expand_as(cls_target)
            if mask.any():
                loss_cls += self.bce(pred_cls, cls_target)[mask].mean() * self.cls_gain

        total = loss_box + loss_obj + loss_cls
        return total, torch.cat(
            [loss_box.unsqueeze(0), loss_obj.unsqueeze(0), loss_cls.unsqueeze(0)]
        )

    def _build_targets(self, targets, img_size):
        from .data import build_targets

        return build_targets(targets, self.anchors, self.strides.tolist(), img_size)

    @staticmethod
    def _ciou(pred_cx, pred_cy, pred_w, pred_h, gt_cx, gt_cy, gt_w, gt_h):
        pred_x1 = pred_cx - pred_w / 2
        pred_y1 = pred_cy - pred_h / 2
        pred_x2 = pred_cx + pred_w / 2
        pred_y2 = pred_cy + pred_h / 2

        gt_x1 = gt_cx - gt_w / 2
        gt_y1 = gt_cy - gt_h / 2
        gt_x2 = gt_cx + gt_w / 2
        gt_y2 = gt_cy + gt_h / 2

        inter_x1 = torch.maximum(pred_x1, gt_x1)
        inter_y1 = torch.maximum(pred_y1, gt_y1)
        inter_x2 = torch.minimum(pred_x2, gt_x2)
        inter_y2 = torch.minimum(pred_y2, gt_y2)

        inter = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(
            inter_y2 - inter_y1, min=0
        )

        pred_area = pred_w * pred_h
        gt_area = gt_w * gt_h
        union = pred_area + gt_area - inter + 1e-8
        iou = inter / union

        pred_c = torch.stack([pred_cx, pred_cy], dim=-1)
        gt_c = torch.stack([gt_cx, gt_cy], dim=-1)

        enc_x1 = torch.minimum(pred_x1, gt_x1)
        enc_y1 = torch.minimum(pred_y1, gt_y1)
        enc_x2 = torch.maximum(pred_x2, gt_x2)
        enc_y2 = torch.maximum(pred_y2, gt_y2)

        enc_diag = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-8
        center_dist = (pred_c[..., 0] - gt_c[..., 0]) ** 2 + (
            pred_c[..., 1] - gt_c[..., 1]
        ) ** 2

        v = (4 / (3.14159265**2)) * (
            torch.atan(gt_w / (gt_h + 1e-8)) - torch.atan(pred_w / (pred_h + 1e-8))
        ) ** 2
        alpha = v / (1 - iou + v + 1e-8)

        return iou - center_dist / enc_diag - alpha * v
