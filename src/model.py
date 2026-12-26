from collections import OrderedDict
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.rpn import AnchorGenerator, RegionProposalNetwork, RPNHead
from torchvision.ops import MultiScaleRoIAlign, boxes as box_ops, roi_align
from torchvision.ops.misc import FrozenBatchNorm2d

class SemanticHead(nn.Module):
    def __init__(self, ch=256, n_levels=5):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(ch, ch, 1) for _ in range(n_levels)])
        self.convs = nn.Sequential(*[m for _ in range(4) for m in (nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True))])
        self.embed = nn.Conv2d(ch, ch, 1); self.cls = nn.Conv2d(ch, 2, 1)
        nn.init.zeros_(self.embed.weight); nn.init.zeros_(self.embed.bias)
    def forward(self, feats):
        feats = list(feats.values()) if isinstance(feats, dict) else feats
        tgt = feats[1].shape[-2:]; x = 0
        for lat, f in zip(self.lateral, feats):
            f = lat(f)
            if f.shape[-2:] != tgt: f = F.interpolate(f, size=tgt, mode="bilinear", align_corners=False)
            x = x + f
        x = self.convs(x)
        return self.cls(x), self.embed(x)

class BoxHead(nn.Module):
    def __init__(self, ch=256, res=7, fc=1024):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(ch * res * res, fc), nn.Linear(fc, fc)
        self.cls, self.reg = nn.Linear(fc, 2), nn.Linear(fc, 4)
        nn.init.normal_(self.cls.weight, std=0.01); nn.init.normal_(self.reg.weight, std=0.001)
        nn.init.zeros_(self.cls.bias); nn.init.zeros_(self.reg.bias)
    def forward(self, x):
        x = F.relu(self.fc1(x.flatten(1))); x = F.relu(self.fc2(x))
        return self.cls(x), self.reg(x)

class MaskHead(nn.Module):
    def __init__(self, ch=256, with_res=False):
        super().__init__()
        self.conv_res = nn.Conv2d(ch, ch, 1) if with_res else None
        self.convs = nn.Sequential(*[m for _ in range(4) for m in (nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True))])
        self.up = nn.ConvTranspose2d(ch, ch, 2, stride=2); self.logits = nn.Conv2d(ch, 1, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu"); nn.init.zeros_(m.bias)
        nn.init.normal_(self.logits.weight, std=0.001)
    def features(self, x, res=None):
        if res is not None and self.conv_res is not None: x = x + self.conv_res(res)
        return self.convs(x)
    def predict(self, f): return self.logits(F.relu(self.up(f)))

def make_backbone(name):
    if name == "resnet50_coco":
        try:
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
            ref = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1, trainable_backbone_layers=5)
            return ref.backbone, ref
        except Exception:
            name = "resnet50"
    from torchvision.models import ResNet50_Weights, ResNet101_Weights
    w = {"resnet50": ResNet50_Weights.IMAGENET1K_V1, "resnet101": ResNet101_Weights.IMAGENET1K_V1}[name]
    return resnet_fpn_backbone(backbone_name=name, weights=w, trainable_layers=5, norm_layer=FrozenBatchNorm2d), None

class HTC(nn.Module):
    def __init__(self, cfg, num_samples=512, pos_frac=0.25):
        super().__init__()
        self.cfg = cfg; self.num_samples, self.pos_frac = num_samples, pos_frac
        self.stage_iou, self.stage_w = tuple(cfg["stage_iou"]), tuple(cfg["stage_w"])
        self.sem_w, self.sem_fg_w = cfg["sem_w"], cfg["sem_fg_w"]
        self.use_sem, self.info_flow = cfg["use_sem"], cfg["info_flow"]
        self.backbone, ref = make_backbone(cfg["backbone"])
        ch = self.backbone.out_channels
        ratios = (tuple(cfg["anchor_ratios"]),) * len(cfg["anchor_sizes"])
        anchor = AnchorGenerator(sizes=tuple(tuple(s) for s in cfg["anchor_sizes"]), aspect_ratios=ratios)
        self.rpn = RegionProposalNetwork(anchor, RPNHead(ch, anchor.num_anchors_per_location()[0]),
                                         0.7, 0.3, 256, 0.5, {"training": 2000, "testing": 1000}, {"training": 1000, "testing": 1000}, 0.7)
        self.pool_size = cfg["mask_pool"]; self.mask_res = 2 * self.pool_size
        self.box_pool = MultiScaleRoIAlign(["0", "1", "2", "3"], 7, 2)
        self.mask_pool = MultiScaleRoIAlign(["0", "1", "2", "3"], self.pool_size, 2)
        self.box_heads = nn.ModuleList([BoxHead(ch) for _ in range(3)])
        self.mask_heads = nn.ModuleList([MaskHead(ch, with_res=(i > 0)) for i in range(3)])
        self.coders = [det_utils.BoxCoder(w) for w in ((10., 10., 5., 5.), (20., 20., 10., 10.), (30., 30., 15., 15.))]
        self.semantic = SemanticHead(ch) if self.use_sem else None
        if ref is not None: self._init_from_coco(ref)

    def _init_from_coco(self, ref):
        try:
            for bh in self.box_heads:
                bh.fc1.load_state_dict(ref.roi_heads.box_head.fc6.state_dict())
                bh.fc2.load_state_dict(ref.roi_heads.box_head.fc7.state_dict())
            for mh in self.mask_heads:
                for i in range(4): mh.convs[2 * i].load_state_dict(ref.roi_heads.mask_head[i][0].state_dict())
                mh.up.load_state_dict(ref.roi_heads.mask_predictor.conv5_mask.state_dict())
        except Exception:
            pass

    def _extract(self, pool, feats, sem_feat, boxes, sizes, out):
        x = pool(feats, boxes, sizes)
        if sem_feat is not None:
            s = roi_align(sem_feat, boxes, (out, out), spatial_scale=1.0 / 8, sampling_ratio=2, aligned=True)
            x = x + s.to(x.dtype)
        return x

    def _mask_forward(self, t, mf):
        last = None
        if self.info_flow:
            for i in range(t): last = self.mask_heads[i].features(mf, last)
        return self.mask_heads[t].predict(self.mask_heads[t].features(mf, last))

    def _sample(self, props, gt_boxes, thr):
        rois, matched, labels, is_gt = [], [], [], []
        for p, g in zip(props, gt_boxes):
            allb = torch.cat([p, g], 0)
            gflag = torch.zeros(allb.shape[0], dtype=torch.bool, device=allb.device); gflag[p.shape[0]:] = True
            if g.shape[0] == 0:
                m = torch.zeros(allb.shape[0], dtype=torch.long, device=allb.device); lab = torch.zeros_like(m)
            else:
                mx, m = box_ops.box_iou(g, allb).max(0); lab = (mx >= thr).long()
            pos, neg = torch.where(lab == 1)[0], torch.where(lab == 0)[0]
            npos = min(int(self.num_samples * self.pos_frac), pos.numel())
            pos = pos[torch.randperm(pos.numel(), device=pos.device)[:npos]]
            nneg = min(self.num_samples - npos, neg.numel())
            neg = neg[torch.randperm(neg.numel(), device=neg.device)[:nneg]]
            keep = torch.cat([pos, neg])
            rois.append(allb[keep]); matched.append(m[keep]); labels.append(lab[keep]); is_gt.append(gflag[keep])
        return rois, matched, labels, is_gt

    def _mask_targets(self, rois, matched, gt_masks):
        outs, s = [], self.mask_res
        for r, m, gm in zip(rois, matched, gt_masks):
            if r.shape[0] == 0: continue
            uniq, inv = torch.unique(m, return_inverse=True)
            rr = torch.cat([inv.to(r.dtype)[:, None], r], 1)
            outs.append(roi_align(gm[uniq][:, None].float(), rr, (s, s), 1.0, 0, True)[:, 0])
        return (torch.cat(outs) >= 0.5).float()

    def _rpn(self, images, sizes, feats, targets=None):
        il = ImageList(images, sizes)
        with torch.autocast(device_type=images.device.type, enabled=False):
            return self.rpn(il, OrderedDict((k, v.float()) for k, v in feats.items()), targets)

    def forward_train(self, images, sizes, targets):
        feats = self.backbone(images)
        sem_logits, sem_feat = self.semantic(feats) if self.use_sem else (None, None)
        proposals, losses = self._rpn(images, sizes, feats, targets); losses = dict(losses)
        gt_boxes = [t["boxes"] for t in targets]; gt_masks = [t["masks"] for t in targets]
        props = [p.detach().float() for p in proposals]
        for t in range(3):
            w = self.stage_w[t]
            rois, matched, labels, is_gt = self._sample(props, gt_boxes, self.stage_iou[t])
            x = self._extract(self.box_pool, feats, sem_feat, rois, sizes, 7)
            cls, reg = self.box_heads[t](x); cls, reg = cls.float(), reg.float()
            lab = torch.cat(labels)
            reg_t = torch.cat([self.coders[t].encode_single(g[m], r) if g.shape[0] else torch.zeros_like(r) for r, m, g in zip(rois, matched, gt_boxes)])
            pos = lab == 1
            losses[f"s{t}_cls"] = w * F.cross_entropy(cls, lab)
            losses[f"s{t}_reg"] = w * F.smooth_l1_loss(reg[pos], reg_t[pos], beta=1.0, reduction="sum") / max(lab.numel(), 1)
            pos_rois = [r[l == 1] for r, l in zip(rois, labels)]; pos_match = [m[l == 1] for m, l in zip(matched, labels)]
            if sum(r.shape[0] for r in pos_rois) > 0:
                mf = self._extract(self.mask_pool, feats, sem_feat, pos_rois, sizes, self.pool_size)
                logits = self._mask_forward(t, mf)[:, 0].float()
                losses[f"s{t}_mask"] = w * F.binary_cross_entropy_with_logits(logits, self._mask_targets(pos_rois, pos_match, gt_masks))
            else:
                losses[f"s{t}_mask"] = reg.sum() * 0.0
            if t < 2:
                with torch.no_grad():
                    counts = [r.shape[0] for r in rois]; props = []
                    for r, d, sz, g in zip(rois, reg.detach().split(counts), sizes, is_gt):
                        props.append(box_ops.clip_boxes_to_image(self.coders[t].decode_single(d, r), sz)[~g])
        if self.use_sem:
            up = F.interpolate(sem_logits.float(), size=images.shape[-2:], mode="bilinear", align_corners=False)
            tg = torch.full((images.shape[0],) + tuple(images.shape[-2:]), 255, dtype=torch.long, device=images.device)
            for b, (h, w_) in enumerate(sizes):
                tg[b, :h, :w_] = (gt_masks[b] > 0).any(0).long() if gt_masks[b].shape[0] else 0
            losses["sem"] = self.sem_w * F.cross_entropy(up, tg, weight=torch.tensor([1.0, self.sem_fg_w], device=images.device), ignore_index=255)
        return losses

    @torch.no_grad()
    def predict(self, images, sizes, metas, score_thr=0.05, nms_thr=0.7, max_det=100, pre_nms=500):
        feats = self.backbone(images)
        sem_feat = self.semantic(feats)[1] if self.use_sem else None
        proposals, _ = self._rpn(images, sizes, feats)
        rois = [p.float() for p in proposals]; counts = [r.shape[0] for r in rois]
        stage_scores = []
        for t in range(3):
            x = self._extract(self.box_pool, feats, sem_feat, rois, sizes, 7)
            cls, reg = self.box_heads[t](x); cls, reg = cls.float(), reg.float()
            stage_scores.append(F.softmax(cls, 1)[:, 1].split(counts))
            rois = [box_ops.clip_boxes_to_image(self.coders[t].decode_single(d, r), sz) for r, d, sz in zip(rois, reg.split(counts), sizes)]
        kb, ks = [], []
        for i in range(len(rois)):
            s = torch.stack([stage_scores[t][i] for t in range(3)]).mean(0); b = rois[i]
            k = s > score_thr; b, s = b[k], s[k]
            if b.shape[0]:
                k = box_ops.remove_small_boxes(b, max(1.0, 2.0 * min(metas[i]["sx"], metas[i]["sy"]))); b, s = b[k], s[k]
            if b.shape[0]:
                top = s.argsort(descending=True)[:pre_nms]; b, s = b[top], s[top]
                k = box_ops.nms(b, s, nms_thr)[:max_det]; b, s = b[k], s[k]
            kb.append(b); ks.append(s)
        probs = [None] * len(rois)
        if sum(b.shape[0] for b in kb) > 0:
            mf = self._extract(self.mask_pool, feats, sem_feat, kb, sizes, self.pool_size)
            last, acc = None, 0
            for t in range(3):
                last = self.mask_heads[t].features(mf, last if self.info_flow else None)
                acc = acc + torch.sigmoid(self.mask_heads[t].predict(last).float())
            probs = list((acc / 3).split([b.shape[0] for b in kb]))
        return [{"boxes": b, "scores": s, "probs": p} for b, s, p in zip(kb, ks, probs)]
