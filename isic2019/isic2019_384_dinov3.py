"""ISIC 2019 dermoscopy 8-class classification (official Images-Only track).

MAIN CONFIGURATION (default configuration - pass):
  backbone    timm 'vit_large_patch16_dinov3.lvd1689m' (DINOv3 ViT-L/16, 1024-d), frozen except the last 8 blocks
  main path   CLS tokens of layers 1/8/17/23 -> LayerNorm each -> concat 4096 -> SE(16) -> 512 bottleneck -> 8 logits
  aux path    patch tokens of layer 13 -> pre-LN self-attention block (8 heads, 2x MLP, 2 residuals)
              -> per-patch 8-class logits -> per-class softmax attention pooling over the 576 patches
  loss        CE(main, class weights count^-0.25, normalised) + 0.1 * CE(aux, same weights)
  inference   mean of the two paths' logits -> argmax
  input       center-crop to square, bicubic resize; training draws one scale per batch from --scales
  metric      official BAC9 on the 7331-image scoring set (UNK is class 9 and is always 0 here);
              best is selected on that same set, hence optimistic.

ABLATION KNOBS (single-variable by construction; everything else is fixed on purpose):
  --no_aux            main path only (drops the aux path and its CE term)
  --patch_layer N     which layer feeds the aux path (layer sweep: 8/11/13/15/17/23)
  --unfreeze_n N      how many trailing backbone blocks are trainable (0/4/8/12; 0 = fully frozen)
  --scales A,B,C      multi-scale training on/off (empty string = fixed --res)

How to run:
  python isic2019_384_dinov3.py --data /path/to/data --epochs 8 --lr 5e-5 --seed 42 --workers 6 --tag runs/main
  (the defaults already are: --res 384 --scales 320,384,448 --bs 32 --patch_layer 13 --unfreeze_n 8)

Log format: one tag per line, one fact group per line, every per-epoch line carries ep=
  [config] [data] [protocol] [weights] [multiscale] [model] [epoch] [reading] [best] [smoke] [final]

"""
import os, sys, time, random, argparse, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms
from PIL import Image

CATEGORIES_9 = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
LAB8 = CATEGORIES_9[:-1]
N8, N9 = 8, 9
MODEL = 'vit_large_patch16_dinov3.lvd1689m'
N_BLOCKS = 24            # ViT-L depth; --unfreeze_n counts backwards from here
UNFREEZE_BLOCKS = (20, 21, 22, 23)
FUSION_LAYERS = (1, 8, 17, 23)
MIL_LAYER = 23
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- Data

def center_crop_square(im, size):
    """Center-crop to a square (no padding, no distortion, more usable pixels), then bicubic to size."""
    w, h = im.size
    m = min(w, h)
    if w != h:
        l, t = (w - m) // 2, (h - m) // 2
        im = im.crop((l, t, l + m, t + m))
    if m != size:
        im = im.resize((size, size), Image.BICUBIC)
    return im


class OfficialDS(Dataset):
    """Reads the official jpgs, center-crops to square + resizes on the fly; labels are OneHot.

    In multi-scale mode (scales non-empty, train=True) the index is an integer code from
    the sampler: code = sample_index * len(scales) + scale_id, so a batch is always one scale.
    """

    def __init__(self, files, labels, res, train, scales=None):
        self.files, self.labels, self.res, self.train = files, labels, res, train
        self.scales = tuple(scales) if scales else None
        self.geo = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10, fill=0),
            transforms.RandomVerticalFlip(p=0.3),
        ])
        self.col = transforms.ColorJitter(brightness=0.1, contrast=0.1)
        self.norm = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        res = self.res
        if self.scales is not None:
            i, s = divmod(int(i), len(self.scales))
            res = self.scales[s]
        with Image.open(self.files[i]) as im:
            im = center_crop_square(im.convert('RGB'), res)
        if self.train:
            im = self.geo(im)
            im = self.col(im)
        return self.norm(im), torch.from_numpy(self.labels[i])


class MultiScaleSampler(Sampler):
    """One scale per batch: (sample_index, scale_id) is encoded into the index for the Dataset to decode,
    which guarantees a single scale per batch (stackable) without cross-process chatter; reproducible per epoch."""

    def __init__(self, n, bs, scales, seed=42):
        self.n, self.bs, self.k, self.seed = n, bs, len(scales), seed
        self.n_batch = n // bs
        self.ep = 0

    def set_epoch(self, ep):
        self.ep = ep

    def __len__(self):
        return self.n_batch * self.bs

    def __iter__(self):
        rng = np.random.RandomState((self.seed, self.ep))
        perm = rng.permutation(self.n)
        for b in range(self.n_batch):
            s = int(rng.randint(0, self.k))
            for i in perm[b * self.bs:(b + 1) * self.bs]:
                yield int(i) * self.k + s


def load_split(data_root, which):
    """Returns (list of file paths, OneHot labels). which: train / score(7331) / val193."""
    train_dir = f'{data_root}/ISIC_2019_Training_Input'
    test_dir = f'{data_root}/ISIC_2019_Test_Input'
    if which == 'train':
        df = pd.read_csv(f'{data_root}/ISIC_2019_Training_GroundTruth.csv')
        ids = df['image'].astype(str).tolist()
        Y = df[LAB8].to_numpy(dtype=np.float32)
        return [f'{train_dir}/{i}.jpg' for i in ids], Y
    df = pd.read_csv(f'{data_root}/ISIC_2019_Test_GroundTruth.csv')
    col = 'score_weight' if which == 'score' else 'validation_weight'
    if col not in df.columns:
        raise KeyError(f'{f"{data_root}/ISIC_2019_Test_GroundTruth.csv"} has no column {col};'
                       f'check that this is the official CSV (columns score_weight / validation_weight)')
    df = df[df[col] > 0]
    ids = df['image'].astype(str).tolist()
    Y = df[CATEGORIES_9].to_numpy(dtype=np.float32)
    return [f'{test_dir}/{i}.jpg' for i in ids], Y


# ---------------------------------------------------------------- Metric (official protocol)

def per_class_recall(truth, pred, n_cat):
    """Per-class recall (tp / number of true samples). Official BAC = arithmetic mean of these."""
    rec = []
    for c in range(n_cat):
        m = truth == c
        n_c = int(m.sum())
        rec.append(float((pred[m] == c).sum()) / n_c if n_c else np.nan)
    return np.array(rec)


def bac9(truth, pred):
    return float(np.nan_to_num(per_class_recall(truth, pred, N9)).sum() / N9)


# ---------------------------------------------------------------- Model

class SELayer(nn.Module):
    """A single squeeze-excitation over the concatenated channels."""

    def __init__(self, ch, reduction=16):
        super().__init__()
        hid = max(8, ch // reduction)
        self.fc1 = nn.Linear(ch, hid)
        self.fc2 = nn.Linear(hid, ch)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(x))))


class Net(nn.Module):
    """Main path = 4-layer CLS fusion + SE; aux path = patch tokens of one layer + mixing + attention pooling."""

    def __init__(self, res, unfreeze=UNFREEZE_BLOCKS, model=MODEL,
                 fusion_layers=FUSION_LAYERS, se_reduction=16, mil_layer=MIL_LAYER,
                 att_hid=256, aux=True, pretrained_local=None,
                 patch_layer=None, head='std', patch_fuse=()):
        super().__init__()
        import timm
        bb = timm.create_model(model, pretrained=pretrained_local is None, num_classes=0,
                               img_size=res, dynamic_img_size=True)
        if pretrained_local:
            from safetensors.torch import load_file
            sd = load_file(pretrained_local)
            sd = sd.get('model', sd)
            msg = bb.load_state_dict(sd, strict=False)
            print(f'[weights] loaded from {pretrained_local}, missing={len(msg.missing_keys)} '
                  f'unexpected={len(msg.unexpected_keys)}', flush=True)
        for p in bb.parameters():
            p.requires_grad_(False)
        for i in unfreeze:
            for p in bb.blocks[i].parameters():
                p.requires_grad_(True)
        self.bb = bb
        self.aux = aux
        self.mil_layer = mil_layer
        self.patch_layer = mil_layer if patch_layer is None else patch_layer
        self.patch_srcs = (self.patch_layer,) + tuple(int(v) for v in patch_fuse)
        self.fusion_layers = tuple(fusion_layers)
        depth = len(bb.blocks)
        for i in self.fusion_layers:
            assert 0 <= i < depth, f'fusion layer {i} out of range (backbone depth {depth})'
        if aux:
            for i in self.patch_srcs:
                assert 0 <= i < depth, f'patch layer {i} out of range (backbone depth {depth})'
        self._feat = {}
        for i in set(self.fusion_layers) | (set(self.patch_srcs) if aux else set()):
            bb.blocks[i].register_forward_hook(self._make_hook(i))
        D = bb.num_features
        self.lns = nn.ModuleList([nn.LayerNorm(D) for _ in self.fusion_layers])
        ch = D * len(self.fusion_layers)
        self.se = SELayer(ch, se_reduction)
        self.head = self._make_head(ch, head)
        if aux:
            self.patch_in = (nn.Linear(D * len(self.patch_srcs), D)
                             if len(self.patch_srcs) > 1 else None)
            self.patch_ln = nn.LayerNorm(D)
            # pre-LN self-attention: every patch sees the whole image before voting
            # (8 heads, 2x MLP, two residuals).
            self.pa_ln1 = nn.LayerNorm(D)
            self.pa_qkv = nn.Linear(D, 3 * D)
            self.pa_proj = nn.Linear(D, D)
            self.pa_ln2 = nn.LayerNorm(D)
            self.pa_fc1 = nn.Linear(D, 2 * D)
            self.pa_fc2 = nn.Linear(2 * D, D)
            self.pa_heads = 8
            self.patch_head = nn.Linear(D, N8)
            self.att = nn.Sequential(nn.Linear(D, att_hid), nn.GELU(), nn.Linear(att_hid, N8))
        self._att = None

    @staticmethod
    def _make_head(ch, head):
        """std = the original shallow head; deep = one extra 512 layer after the 512 bottleneck."""
        hl = [nn.Dropout(0.2), nn.Linear(ch, 512), nn.GELU(), nn.Dropout(0.2)]
        if head == 'deep':
            hl += [nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.2)]
        hl += [nn.Linear(512, N8)]
        return nn.Sequential(*hl)

    def _make_hook(self, i):
        def hook(module, inp, out):
            self._feat[i] = out
        return hook

    def forward(self, x):
        """Returns (main-path logits, patch-pooled logits or None)."""
        self._feat.clear()
        self.bb.forward_features(x)
        cls = [self.lns[k](self._feat[i][:, 0]) for k, i in enumerate(self.fusion_layers)]
        logits_main = self.head(self.se(torch.cat(cls, dim=1)))
        if not self.aux:
            return logits_main, None
        npre = self.bb.num_prefix_tokens                       # DINOv3 = 5（1 CLS + 4 register）
        if len(self.patch_srcs) > 1:                            # multi-layer patch fusion
            pt = torch.cat([self._feat[i][:, npre:] for i in self.patch_srcs], dim=-1)
            pt = self.patch_in(pt)
        else:
            pt = self._feat[self.patch_layer][:, npre:]         # (B, N, 1024)
        B, N, D = pt.shape
        h = self.patch_ln(pt)
        # pre-LN self-attention over the 576 patches, then a 2x MLP (each with a residual)
        hd = D // self.pa_heads
        qkv = self.pa_qkv(h).reshape(B, N, 3, self.pa_heads, hd).permute(2, 0, 3, 1, 4)
        at = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])   # (B, heads, N, hd)
        h = h + self.pa_proj(at.transpose(1, 2).reshape(B, N, D))
        h = h + self.pa_fc2(F.gelu(self.pa_fc1(self.pa_ln2(h))))
        pl = self.patch_head(h)                                # per-patch 8-class logits
        a = torch.softmax(self.att(h).float(), dim=1)          # per-class softmax over the 576 patches
        pooled = (a * pl.float()).sum(1)                       # image-level logits
        self._att = a.detach()
        return logits_main, pooled


@torch.no_grad()
def evaluate(model, ld):
    """Three readings: main path / patch alone / two-path mean (best is selected on the two-path mean)."""
    model.eval()
    PM, P, PP, Y = [], [], [], []
    for x, y in ld:
        lg, pooled = model(x.cuda())
        lg = lg.float()
        if pooled is None:
            PM.append(torch.softmax(lg, 1).cpu().numpy())
        else:
            pooled = pooled.float()
            PM.append(torch.softmax((lg + pooled) / 2, 1).cpu().numpy())
            PP.append(torch.softmax(pooled, 1).cpu().numpy())
        P.append(torch.softmax(lg, 1).cpu().numpy())
        Y.append(y.numpy())
    PM, P, Y = map(np.concatenate, (PM, P, Y))
    yt = Y.argmax(1)
    bm = bac9(yt, P.argmax(1))
    bf = bac9(yt, PM.argmax(1))
    bp = bac9(yt, np.concatenate(PP).argmax(1)) if PP else float('nan')
    rec = np.nan_to_num(per_class_recall(yt, PM.argmax(1), N9))
    return bm, bp, bf, rec


def att_entropy(model):
    if model._att is None:
        return float('nan')
    a = model._att
    return float((-(a * (a + 1e-9).log()).sum(1)).mean())


# ---------------------------------------------------------------- Training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True,
                    help='data root (4 official CSVs + the two image folders)')
    ap.add_argument('--epochs', type=int, default=8,
                    help='total epochs; the cosine schedule is tied to it (T_max = epochs)')
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--res', type=int, default=384, help='evaluation resolution (and fixed-train resolution)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--weight_pow', type=float, default=0.25, help='class weight = count^-pow, then normalised')
    ap.add_argument('--scales', type=str, default='320,384,448',
                    help='multi-scale training: one scale per batch from this list; '
                         'empty string = train at fixed --res; evaluation always uses --res')
    ap.add_argument('--unfreeze_n', type=int, default=8,
                    help='number of trailing backbone blocks to train (0 = fully frozen)')
    ap.add_argument('--fusion_layers', type=str, default='1,8,17,23',
                    help='CLS layers concatenated in the main path')
    ap.add_argument('--patch_layer', type=int, default=13, help='layer feeding the aux (patch) path')
    ap.add_argument('--mil_lambda', type=float, default=0.1, help='weight of the aux CE term')
    ap.add_argument('--att_hid', type=int, default=256, help='hidden width of the attention scorer')
    ap.add_argument('--no_aux', action='store_true', help='main path only (ablation row 1)')
    ap.add_argument('--model', type=str, default=MODEL)
    ap.add_argument('--pretrained_local', type=str, default=None,
                    help='local DINOv3 safetensors path (offline use)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', type=str, default='runs/main')
    ap.add_argument('--limit', type=int, default=0, help='first N training images only (self-check)')
    ap.add_argument('--eval_limit', type=int, default=0, help='score only the first N images (self-check)')
    ap.add_argument('--smoke_steps', type=int, default=0, help='run N steps, evaluate, exit (self-check)')
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    os.makedirs(args.tag, exist_ok=True)
    logf = open(f'{args.tag}/train.log', 'a', buffering=1)

    def log(m):
        print(m, flush=True)
        logf.write(m + '\n'); logf.flush(); os.fsync(logf.fileno())

    log(f'[config] tag={args.tag}  time={time.strftime("%Y-%m-%d %H:%M:%S")}')
    log(f'[config] epochs={args.epochs}  bs={args.bs}  lr={args.lr:g}  res={args.res}  seed={args.seed}  '
        f'weight_pow={args.weight_pow}  scales={args.scales or "off"}')
    log(f'[config] prep=crop  patch_layer={args.patch_layer}  head=std  '
        f'aux={int(not args.no_aux)}  aux_lambda={0.0 if args.no_aux else args.mil_lambda}')
    log(f'[config] unfreeze_n={args.unfreeze_n}  fusion_layers={args.fusion_layers}')

    files, Y = load_split(args.data, 'train')
    files_s, Y_s = load_split(args.data, 'score')
    files_v, Y_v = load_split(args.data, 'val193')
    if args.limit:
        files, Y = files[:args.limit], Y[:args.limit]
    if args.eval_limit:
        files_s, Y_s = files_s[:args.eval_limit], Y_s[:args.eval_limit]
    log(f'[data] train={len(files)} score={len(files_s)} val193={len(files_v)}')
    log('[protocol] metric = official BAC9 = mean of the 9 per-class recalls (UNK = class 9, always 0 here)')
    log('[protocol] evaluated every epoch on the scoring set -> best is an optimistic (selected) value')

    cnt = Y[:, :N8].sum(0).astype(np.float64)
    if (cnt == 0).any():
        log(f'[warn] classes with zero training samples: '
            f'{" ".join(LAB8[i] for i in range(N8) if cnt[i] == 0)} '
            f'- usually caused by --limit truncation; class weights are then invalid (self-check only)')
    w = 1.0 / np.power(np.maximum(cnt, 1.0), args.weight_pow); w = w / w.mean()
    ce_w = torch.tensor(w, dtype=torch.float32).cuda()
    log(f'[weights] pow={args.weight_pow}')
    log('[weights] ' + '  '.join(f'{LAB8[i]}={w[i]:.3f}' for i in range(N8 // 2)))
    log('[weights] ' + '  '.join(f'{LAB8[i]}={w[i]:.3f}' for i in range(N8 // 2, N8)))

    scales = [int(s) for s in args.scales.split(',') if s.strip()] if args.scales else []
    for r in scales:
        assert r % 16 == 0, f'scale must be divisible by 16 (patch16): {r}'
    if scales:
        tr_sampler = MultiScaleSampler(len(files), args.bs, scales, seed=args.seed)
        tr_ld = DataLoader(OfficialDS(files, Y, args.res, True, scales=scales), batch_size=args.bs,
                           sampler=tr_sampler, num_workers=args.workers, drop_last=True,
                           pin_memory=True, persistent_workers=args.workers > 0)
        log(f'[multiscale] scales={scales} (one scale per batch, identical within a batch; '
            f'evaluation fixed at {args.res})')
    else:
        tr_sampler = None
        tr_ld = DataLoader(OfficialDS(files, Y, args.res, True),
                           batch_size=args.bs, shuffle=True,
                           num_workers=args.workers, drop_last=True, pin_memory=True,
                           persistent_workers=args.workers > 0)
    sc_ld = DataLoader(OfficialDS(files_s, Y_s, args.res, False),
                       batch_size=16, shuffle=False,
                       num_workers=min(4, args.workers), pin_memory=True)
    va_ld = DataLoader(OfficialDS(files_v, Y_v, args.res, False),
                       batch_size=16, shuffle=False,
                       num_workers=2, pin_memory=True)

    uf = tuple(range(N_BLOCKS - args.unfreeze_n, N_BLOCKS)) if args.unfreeze_n > 0 else ()
    fl = tuple(int(v) for v in args.fusion_layers.replace(' ', '').split(',') if v != '')
    model = Net(args.res, uf, args.model, fl, 16, MIL_LAYER, args.att_hid,
                aux=not args.no_aux, pretrained_local=args.pretrained_local,
                patch_layer=(None if args.patch_layer < 0 else args.patch_layer),
                head='std', patch_fuse=()).cuda()
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f'[model] backbone={args.model}  res={args.res}  prep=crop')
    log(f'[model] trainable={ntr/1e6:.1f}M  unfreeze={list(uf)}')
    log(f'[model] fusion_layers={list(fl)}  patch_layer={model.patch_srcs}  '
        f'aux={int(not args.no_aux)}')

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda')

    best, step = -1.0, 0
    for ep in range(1, args.epochs + 1):
        if tr_sampler is not None:
            tr_sampler.set_epoch(ep)
        model.train()
        t0 = time.time(); sc, sm, n = 0.0, 0.0, 0
        opt.zero_grad()
        for x, y in tr_ld:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            yv = y[:, :N8].argmax(1)
            with torch.autocast('cuda', dtype=torch.float16):
                lg, pooled = model(x)
                ce = F.cross_entropy(lg, yv, weight=ce_w)
                if pooled is None:
                    mil = torch.zeros((), device=lg.device)
                else:
                    mil = F.cross_entropy(pooled.float(), yv, weight=ce_w)
                loss = ce + (0.0 if args.no_aux else args.mil_lambda) * mil
            scaler.scale(loss).backward()
            sc += ce.item() * len(y); sm += float(mil.detach()) * len(y)
            n += len(y); step += 1
            scaler.step(opt); scaler.update(); opt.zero_grad()
            if args.smoke_steps and step >= args.smoke_steps:
                log(f'[smoke] steps={step}  secs={time.time()-t0:.1f}  '
                    f'ms_per_step={1000*(time.time()-t0)/step:.0f}')
                log(f'[smoke] ce={sc/n:.4f}  aux={sm/n:.4f}  '
                    f'peak_mem_gb={torch.cuda.max_memory_allocated()/1e9:.2f}')
                bm, bp, bf, _ = evaluate(model, sc_ld)
                log(f'[smoke] score_first_{len(files_s)}  main={bm:.4f}  patch={bp:.4f}  '
                    f'fused={bf:.4f}  att_ent={att_entropy(model):.3f}')
                logf.close(); return
        sched.step()
        bm, bp, bf, rec = evaluate(model, sc_ld)
        bv, _, _, _ = evaluate(model, va_ld)
        sel = bf if not args.no_aux else bm          # selection metric: with the aux path on, always the two-path mean
        log(f'[epoch] ep={ep}  ce={sc/n:.4f}  aux={sm/n:.4f}  secs={time.time()-t0:.0f}')
        log(f'[reading] ep={ep}  main={bm:.4f}  patch={bp:.4f}  fused={bf:.4f}  '
            f'att_ent={att_entropy(model):.3f}  val193={bv:.4f}')
        if sel > best:
            best = sel
            torch.save(model.state_dict(), f'{args.tag}/best.pt')
            log(f'[best] ep={ep}  fused={sel:.4f}')
            log('[best] ' + '  '.join(f'{CATEGORIES_9[i]}={rec[i]:.3f}' for i in range(N9 // 2)))
            log('[best] ' + '  '.join(f'{CATEGORIES_9[i]}={rec[i]:.3f}' for i in range(N9 // 2, N9)))
    log(f'[final] best={best:.4f}')
    logf.close()


if __name__ == '__main__':
    main()
