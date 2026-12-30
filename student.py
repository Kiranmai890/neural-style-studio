"""Train one small, fixed-style network and evaluate on a scene excluded from training."""

import json
import random
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transfer as vgg
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "preview"
MEDIA = ROOT / "docs/media"


def network():
    return nn.Sequential(
        nn.Conv2d(3, 24, 5, padding=2),
        nn.ReLU(),
        nn.Conv2d(24, 32, 3, padding=2, dilation=2),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=4, dilation=4),
        nn.ReLU(),
        nn.Conv2d(32, 24, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(24, 3, 3, padding=1),
        nn.Sigmoid(),
    )


def train(device):
    rng = random.Random(42)
    torch.manual_seed(42)
    model = network().to(device)
    pairs = [
        (
            vgg.read_rgb(MEDIA / f"{s}.jpg", device, 800),
            vgg.read_rgb(ROOT / f"docs/renders/{s}-wave-35/120.webp", device, 800),
        )
        for s in ("harbor", "fuji")
    ]
    optim = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_trace = []
    for step in range(600):
        patches = []
        for _ in range(4):
            x, y = rng.choice(pairs)
            row, col = rng.randint(0, x.size(2) - 80), rng.randint(0, x.size(3) - 80)
            patches.append([z[:, :, row : row + 80, col : col + 80] for z in (x, y)])
        inputs, targets = map(torch.cat, zip(*patches))
        pred = model(inputs)
        edge = sum(F.l1_loss(pred.diff(dim=i), targets.diff(dim=i)) for i in (2, 3))
        loss = F.l1_loss(pred, targets) + 0.3 * edge
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step % 100 == 0 or step == 599:
            loss_trace.append([step, float(loss.detach())])
            print(loss_trace[-1], flush=True)
    torch.save(model.state_dict(), OUT / "wave.pt")
    return model.eval().cpu(), loss_trace


@torch.no_grad()
def losses(features, pixels, photo, style):
    mean, std = [pixels.new_tensor(a)[None, :, None, None] for a in (vgg.MEAN, vgg.STD)]
    c, g = vgg.describe(features, pixels, mean, std)
    t, _ = vgg.describe(features, photo, mean, std)
    _, s = vgg.describe(features, style, mean, std)
    return dict(
        content=float(vgg.relative_error(c, t)),
        style=float(
            torch.stack([vgg.relative_error(a, b) for a, b in zip(g, s)]).mean()
        ),
    )


def measure(fn, device, n):
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(n):
        start = perf_counter()
        pixels = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    return pixels, dict(
        n=n,
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        images_sec=1000 / np.mean(times),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
    )


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    import sys

    if "--reuse" in sys.argv:
        model = network().eval()
        model.load_state_dict(
            torch.load(OUT / "wave.pt", map_location="cpu", weights_only=True)
        )
        trace = None
    else:
        model, trace = train(devices[-1])
    torch.backends.cudnn.allow_tf32 = False
    axes = {k: {2: "height", 3: "width"} for k in ("photo", "render")}
    torch.onnx.export(
        model,
        torch.rand(1, 3, 64, 64),
        OUT / "wave.onnx",
        opset_version=17,
        input_names=["photo"],
        output_names=["render"],
        dynamic_axes=axes,
    )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(OUT / "wave.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    rows = []
    features = vgg.load_features("cpu")
    for device in devices:
        features.to(device)
        model.to(device)
        for width in (160, 320):
            photo, style = [
                vgg.read_rgb(MEDIA / f"{s}.jpg", device, width)
                for s in ("tiger", "wave")
            ]

            def iterative():
                return next(vgg.optimize(features, photo, style, 35, 12, [12]))[1]

            for method in ("student", "iterative", "identity"):
                if method == "student":
                    with torch.no_grad():
                        result, stats = measure(lambda: model(photo), device, 30)
                    ref = session.run(None, {"photo": photo.cpu().numpy()})[0]
                    stats["onnx_max_abs"] = float(abs(ref - result.cpu().numpy()).max())
                    np.testing.assert_allclose(
                        ref, result.cpu().numpy(), atol=2e-4, rtol=2e-4
                    )
                elif method == "iterative":
                    result, stats = measure(iterative, device, 5)
                else:
                    result, stats = photo, {}
                vgg.as_image(result).save(OUT / f"{device}-{width}-{method}.png")
                row = dict(
                    device=device,
                    width=width,
                    method=method,
                    **stats,
                    **losses(features, result, photo, style),
                )
                rows.append(row)
                (OUT / "progress.json").write_text(json.dumps(rows, allow_nan=False))
                print(row, flush=True)
    driver = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        if "cuda" in devices
        else None
    )
    report = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        driver=driver,
        training=trace,
        gpu=torch.cuda.get_device_name() if driver else None,
        precision="fp32",
        batch=1,
        rows=rows,
    )
    (OUT / "measurements.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
