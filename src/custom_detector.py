import torch
import torch.nn as nn
import numpy as np

from .data import YOLO_ANCHORS, NUM_CLASSES


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBlock(
            channels, channels // 2, kernel_size=1, stride=1, padding=0
        )
        self.conv2 = ConvBlock(
            channels // 2, channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):
        return x + self.conv2(self.conv1(x))


class CSPBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_res=1):
        super().__init__()
        self.downsample = ConvBlock(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        half = out_ch // 2
        self.conv1 = ConvBlock(out_ch, half, kernel_size=1, stride=1, padding=0)
        self.resblocks = nn.Sequential(*[ResBlock(half) for _ in range(num_res)])
        self.conv2 = ConvBlock(half, half, kernel_size=1, stride=1, padding=0)
        self.conv3 = ConvBlock(out_ch, half, kernel_size=1, stride=1, padding=0)
        self.conv_out = ConvBlock(out_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.downsample(x)
        x1 = self.conv1(x)
        x2 = self.conv3(x)
        x1 = self.resblocks(x1)
        x1 = self.conv2(x1)
        return self.conv_out(torch.cat([x1, x2], dim=1))


class SPPF(nn.Module):
    def __init__(self, channels, pool_size=5):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, 1, 1, 0)
        self.pool = nn.MaxPool2d(pool_size, stride=1, padding=pool_size // 2)
        self.conv2 = ConvBlock(channels * 4, channels, 1, 1, 0)

    def forward(self, x):
        x = self.conv1(x)
        p1 = self.pool(x)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        return self.conv2(torch.cat([x, p1, p2, p3], dim=1))


class TinyDetector(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, anchors=None):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = 3
        self.bbox_attrs = 5 + num_classes

        if anchors is None:
            anchors = YOLO_ANCHORS
        self.register_buffer("anchors", anchors)
        self.register_buffer("strides", torch.tensor([8.0, 16.0, 32.0]))

        self.backbone_csp1 = CSPBlock(3, 16, num_res=1)
        self.backbone_csp2 = CSPBlock(16, 32, num_res=2)
        self.backbone_csp3 = CSPBlock(32, 64, num_res=2)
        self.backbone_csp4 = CSPBlock(64, 128, num_res=3)
        self.backbone_csp5 = CSPBlock(128, 256, num_res=3)
        self.sppf = SPPF(256)

        self.neck_conv1 = ConvBlock(256, 128, 1, 1, 0)
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.neck_conv2 = ConvBlock(128, 128, 1, 1, 0)
        self.neck_fuse1_conv = ConvBlock(128 + 128, 128, 1, 1, 0)
        self.neck_fuse1 = ConvBlock(128, 128, 3, 1, 1)

        self.neck_conv3 = ConvBlock(128, 64, 1, 1, 0)
        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.neck_fuse2_conv = ConvBlock(64 + 64, 64, 1, 1, 0)
        self.neck_fuse2 = ConvBlock(64, 64, 3, 1, 1)

        self.head_small = nn.Conv2d(64, self.num_anchors * self.bbox_attrs, 1)
        self.head_medium = nn.Conv2d(128, self.num_anchors * self.bbox_attrs, 1)
        self.head_large = nn.Conv2d(256, self.num_anchors * self.bbox_attrs, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        prior_prob = 0.01
        obj_bias_val = -np.log((1 - prior_prob) / prior_prob)
        for head in [self.head_small, self.head_medium, self.head_large]:
            for a in range(self.num_anchors):
                idx = a * self.bbox_attrs + 4
                head.bias.data[idx] = obj_bias_val

    def forward(self, x):
        c1 = self.backbone_csp1(x)
        c2 = self.backbone_csp2(c1)
        c3 = self.backbone_csp3(c2)
        c4 = self.backbone_csp4(c3)
        c5 = self.backbone_csp5(c4)
        spp = self.sppf(c5)

        n1 = self.neck_conv1(spp)
        n1_up = self.upsample1(n1)
        c4_reduced = self.neck_conv2(c4)
        cat1 = torch.cat([n1_up, c4_reduced], dim=1)
        fuse1 = self.neck_fuse1(self.neck_fuse1_conv(cat1))

        n2 = self.neck_conv3(fuse1)
        n2_up = self.upsample2(n2)
        cat2 = torch.cat([n2_up, c3], dim=1)
        fuse2 = self.neck_fuse2(self.neck_fuse2_conv(cat2))

        out_small = self.head_small(fuse2)
        out_medium = self.head_medium(fuse1)
        out_large = self.head_large(spp)

        outputs = []
        for i, (out, stride) in enumerate(
            zip([out_small, out_medium, out_large], self.strides)
        ):
            bs, _, ny, nx = out.shape
            out = out.view(bs, self.num_anchors, self.bbox_attrs, ny, nx)
            out = out.permute(0, 1, 3, 4, 2).contiguous()
            outputs.append(out)

        return outputs


class CustomDetector(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, img_size=640, anchors=None):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.detector = TinyDetector(num_classes, anchors)

    def forward(self, x, targets=None):
        self.detector.anchors = self.detector.anchors.to(x.device)
        self.detector.strides = self.detector.strides.to(x.device)
        raw_outputs = self.detector(x)
        return raw_outputs

    def decode_predictions(self, raw_outputs, conf_thresh=0.25):
        all_preds = []
        strides = self.detector.strides
        anchors = self.detector.anchors

        for s_idx, out in enumerate(raw_outputs):
            bs, na, ny, nx, attr = out.shape
            stride = strides[s_idx]
            anchor = anchors[s_idx]

            grid_y, grid_x = torch.meshgrid(
                torch.arange(ny, device=out.device, dtype=torch.float32),
                torch.arange(nx, device=out.device, dtype=torch.float32),
                indexing="ij",
            )
            grid = torch.stack([grid_x, grid_y], dim=-1)
            grid = grid.unsqueeze(0).unsqueeze(0).expand(bs, na, ny, nx, 2)

            anchor_wh = anchor.view(1, na, 1, 1, 2).expand(bs, na, ny, nx, 2)

            xy = out[..., 0:2].sigmoid() * 2.0 - 0.5
            wh = (out[..., 2:4].exp()) * anchor_wh

            cx = (xy[..., 0] + grid[..., 0]) * stride
            cy = (xy[..., 1] + grid[..., 1]) * stride
            bw = wh[..., 0]
            bh = wh[..., 1]

            obj_conf = out[..., 4:5].sigmoid()
            cls_conf = out[..., 5:].sigmoid()

            x1 = (cx - bw / 2).unsqueeze(-1)
            y1 = (cy - bh / 2).unsqueeze(-1)
            x2 = (cx + bw / 2).unsqueeze(-1)
            y2 = (cy + bh / 2).unsqueeze(-1)

            scores = obj_conf * cls_conf
            max_scores, max_cls = scores.max(dim=-1, keepdim=True)

            pred = torch.cat(
                [x1, y1, x2, y2, max_scores, max_cls.float()],
                dim=-1,
            )

            pred = pred.view(bs, -1, 6)

            all_preds.append(pred)

        all_preds = torch.cat(all_preds, dim=1)

        results = []
        for b in range(bs):
            p = all_preds[b]
            mask = p[:, 4] > conf_thresh
            filtered = p[mask]
            if filtered.shape[0] > 0:
                if filtered.shape[0] > 100:
                    topk_scores, topk_idx = filtered[:, 4].topk(100)
                    filtered = filtered[topk_idx]
                keep = self._nms(filtered, iou_thresh=0.45)
                filtered = filtered[keep]
                if filtered.shape[0] > 50:
                    filtered = filtered[:50]
                results.append(filtered)
            else:
                results.append(torch.zeros((0, 6), device=out.device))

        return results

    @staticmethod
    def _nms(predictions, iou_thresh=0.45):
        if predictions.numel() == 0:
            return torch.tensor([], dtype=torch.long)

        x1 = predictions[:, 0]
        y1 = predictions[:, 1]
        x2 = predictions[:, 2]
        y2 = predictions[:, 3]
        scores = predictions[:, 4]

        order = scores.argsort(descending=True)
        keep = []

        while order.numel() > 0:
            if order.numel() == 1:
                keep.append(order.item())
                break
            i = order[0].item()
            keep.append(i)

            xx1 = torch.maximum(x1[order[1:]], x1[i])
            yy1 = torch.maximum(y1[order[1:]], y1[i])
            xx2 = torch.minimum(x2[order[1:]], x2[i])
            yy2 = torch.minimum(y2[order[1:]], y2[i])

            inter = torch.clamp(xx2 - xx1, min=0) * torch.clamp(yy2 - yy1, min=0)
            area_i = (x2[i] - x1[i]) * (y2[i] - y1[i])
            area_j = (x2[order[1:]] - x1[order[1:]]) * (y2[order[1:]] - y1[order[1:]])
            iou = inter / (area_i + area_j - inter + 1e-8)

            mask = iou <= iou_thresh
            order = order[1:][mask]

        return torch.tensor(keep, dtype=torch.long)
