"""Held-out scene check with deterministic synthetic stress inputs and two photos."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import transfer as vgg
from PIL import Image
from student import MEDIA, OUT, losses, measure, network


def main():
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sources = Path(os.environ["SKLEARN_IMAGES"])
    student = network()
    student.load_state_dict(
        torch.load(OUT / "wave.pt", map_location="cpu", weights_only=True)
    )
    student.to(device).eval()
    model = vgg.load_features(device)
    style = vgg.read_rgb(MEDIA / "wave.jpg", device, 256)
    y, x = np.indices((160, 256))
    edges = (
        np.stack([x % 4 < 2, y % 4 < 2, (x + y) % 7 < 3], axis=-1).astype("uint8") * 255
    )
    ramp = np.broadcast_to(np.arange(256, dtype="uint8")[None, :, None], (160, 256, 3))
    for key, array in [("edges", edges), ("ramp", ramp)]:
        Image.fromarray(array).save(OUT / f"{key}.png")
    records = []
    for scene, source in [
        ("tiger", MEDIA / "tiger.jpg"),
        ("china", sources / "china.jpg"),
        ("flower", sources / "flower.jpg"),
        ("edges", OUT / "edges.png"),
        ("ramp", OUT / "ramp.png"),
    ]:
        photo = vgg.read_rgb(source, device, 256)
        vgg.as_image(photo).save(OUT / f"{scene}-input.png")

        def iterate():
            return next(vgg.optimize(model, photo, style, 35, 12, [12]))[1]

        for method in ["student", "iterative"]:
            if method == "student":
                with torch.no_grad():
                    result, cost = measure(lambda: student(photo), device, 10)
            else:
                result, cost = measure(iterate, device, 3)
            vgg.as_image(result).save(OUT / f"{scene}-{method}.png")
            record = dict(
                scene=scene,
                method=method,
                device=device,
                **cost,
                **losses(model, result, photo, style),
            )
            records.append(record)
            print(scene, method, round(record["style"], 3), flush=True)
    (OUT / "study.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
