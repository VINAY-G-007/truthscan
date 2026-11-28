# TruthScan AI - single-cell Kaggle script (model + training)
import torch, torch.nn as nn, torch.nn.functional as F, timm


class FreqBranch(nn.Module):
    """Frequency-domain branch: FFT log-magnitude spectrum -> small CNN."""
    def __init__(self, out=64):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.net = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, out), nn.ReLU())

    @staticmethod
    def spectrum(x):  # x: B,3,H,W in [0,1]
        g = x.float().mean(1, keepdim=True)
        f = torch.fft.fftshift(torch.fft.fft2(g), dim=(-2, -1))
        m = torch.log1p(f.abs())
        return (m - m.mean((-2, -1), keepdim=True)) / (m.std((-2, -1), keepdim=True) + 1e-6)

    def forward(self, x):
        return self.net(self.spectrum(x))


class TruthScan(nn.Module):
    """CNN (EfficientNet-B0) + ViT-Tiny + FFT branch -> projection -> fusion head."""
    def __init__(self, mode="fusion", pretrained=True):
        super().__init__()
        self.mode = mode
        dims = {}
        if mode in ("fusion", "cnn"):
            self.cnn = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
            dims["cnn"] = self.cnn.num_features
        if mode in ("fusion", "vit"):
            self.vit = timm.create_model("vit_tiny_patch16_224", pretrained=pretrained, num_classes=0)
            dims["vit"] = self.vit.num_features
        if mode in ("fusion", "freq"):
            self.freq = FreqBranch(64)
            dims["freq"] = 64
        self.proj = nn.ModuleDict({k: nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU())
                                   for k, d in dims.items()})
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * len(dims), 128),
                                  nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 2))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x in [0,1]
        xn = (x - self.mean) / self.std
        z = []
        for k in self.proj:
            feat = self.freq(x) if k == "freq" else getattr(self, k)(xn)
            z.append(self.proj[k](feat))
        return self.head(torch.cat(z, 1))


# ===================== TRAINING (Kaggle) =====================
import os, glob, json, random, time, numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

N_TRAIN, N_TEST, EPOCHS, BS = 10000, 2000, 3, 64   # per class / per class / epochs / batch
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."

ROOT = os.path.dirname((glob.glob("/kaggle/input/*/train") + glob.glob("/kaggle/input/*/*/train"))[0])
print("Dataset:", ROOT)

def load(split, n):
    X, Y = [], []
    for y, name in enumerate(["REAL", "FAKE"]):           # 0 = Real, 1 = AI-generated
        files = sorted(glob.glob(f"{ROOT}/{split}/{name}/*"))
        random.Random(0).shuffle(files)
        for f in files[:n]:
            X.append(np.asarray(Image.open(f).convert("RGB").resize((32, 32)), dtype=np.uint8)); Y.append(y)
    return torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).contiguous(), torch.tensor(Y)

Xtr, Ytr = load("train", N_TRAIN); Xte, Yte = load("test", N_TEST)
print("train", tuple(Xtr.shape), "test", tuple(Xte.shape))

def prep(xb):  # uint8 32x32 -> float [0,1] 224x224 (same as the web backend)
    xb = xb.to(dev).float() / 255
    return F.interpolate(xb, size=224, mode="bicubic", align_corners=False).clamp(0, 1)

@torch.no_grad()
def evaluate(m):
    m.eval(); P = []
    for i in range(0, len(Xte), 128):
        P.append(m(prep(Xte[i:i + 128])).softmax(1)[:, 1].cpu())
    P = torch.cat(P).numpy(); y = Yte.numpy()
    return {"acc": float(accuracy_score(y, P > .5)), "f1": float(f1_score(y, P > .5)), "auc": float(roc_auc_score(y, P))}

def run(mode):
    torch.manual_seed(0); t0 = time.time()
    m = TruthScan(mode).to(dev)
    bb = [p for n, p in m.named_parameters() if n.startswith(("cnn.", "vit."))]
    new = [p for n, p in m.named_parameters() if not n.startswith(("cnn.", "vit."))]
    groups = [g for g in ({"params": bb, "lr": 5e-5}, {"params": new, "lr": 5e-4}) if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    steps = EPOCHS * (len(Xtr) // BS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(Xtr)); tot = 0
        for i in range(0, len(Xtr) - BS + 1, BS):
            idx = perm[i:i + BS]
            xb, yb = prep(Xtr[idx]), Ytr[idx].to(dev)
            flip = (torch.rand(len(xb), device=dev) < .5).view(-1, 1, 1, 1)
            xb = torch.where(flip, xb.flip(3), xb)
            loss = F.cross_entropy(m(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        r = evaluate(m)
        print(f"[{mode}] epoch {ep + 1}/{EPOCHS} loss {tot / (len(Xtr) // BS):.4f} test acc {r['acc']:.4f}")
    print(f"[{mode}] done in {time.time() - t0:.0f}s")
    return m, r

results = {}
for mode in ["fusion", "cnn", "vit", "freq"]:             # fusion first -> truthscan.pt is ready early
    m, results[mode] = run(mode)
    if mode == "fusion":
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"{OUT}/truthscan.pt")
    json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
    del m; torch.cuda.empty_cache()
print(json.dumps(results, indent=1))
print("Download truthscan.pt and results.json from the Output tab.")
