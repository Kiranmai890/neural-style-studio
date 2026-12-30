"""Local preview. Raw image body with bounded reading, no files persisted."""

import io
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
model = ort.InferenceSession(
    str(Path(__file__).parent / "preview/wave.onnx"),
    opts,
    providers=["CPUExecutionProvider"],
)
types = {"image/png": "PNG", "image/jpeg": "JPEG"}
LIMIT = 4 * 1024 * 1024


def render(data, kind):
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as im:
            if im.format != types[kind] or getattr(im, "is_animated", False):
                raise HTTPException(415, "Expected a single JPEG or PNG")
            if im.width * im.height > 8_000_000 or min(im.size) < 16:
                raise HTTPException(413, "Use 16 px or larger, up to eight megapixels")
            im.thumbnail((640, 640))
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise HTTPException(422, "Could not decode image") from exc
    x = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    result = model.run(None, {"photo": x})[0][0].transpose(1, 2, 0)
    if not np.isfinite(result).all():
        raise HTTPException(500, "Invalid model output")
    out = io.BytesIO()
    Image.fromarray(np.rint(result.clip(0, 1) * 255).astype("uint8")).save(
        out, format="PNG"
    )
    return out.getvalue()


@app.post("/preview")
async def preview(request: Request):
    start = perf_counter()
    kind = request.headers.get("content-type")
    if kind not in types:
        raise HTTPException(415, "Use JPEG or PNG")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > LIMIT:
            raise HTTPException(413, "Maximum size is 4 MiB")
        data.extend(chunk)
    png = await run_in_threadpool(render, data, kind)
    return Response(
        png,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store",
            "Server-Timing": f"render;dur={(perf_counter() - start) * 1000:.2f}",
        },
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><meta name="viewport" content="width=device-width">
    <title>Prism / Wave study</title><style>body{margin:6vw;background:#162526;color:#f4efda;
    font:18px system-ui}h1{font:52px Georgia}div{display:flex;gap:2%;margin-top:2em}
    img{width:49%;object-fit:contain}input{padding:1em;background:#284345}</style>
    <h1>Prism / Wave study</h1><p>Compare your original with a fixed-style ONNX render.
    JPEG or PNG · 4 MiB maximum · processed locally.</p>
    <input id="pick" type=file accept="image/jpeg,image/png"> <output id="msg"></output>
    <div><img id="before" alt="Original"><img id="after" alt="Wave rendering"></div>
    <script>pick.onchange=async()=>{
    const file=pick.files[0];if(!file)return;pick.disabled=true;msg.textContent='Processing…';
    for(const el of [before,after]){URL.revokeObjectURL(el.src);el.removeAttribute('src')}
    try{const t=performance.now();const r=await fetch('/preview',{method:'POST',body:file});
    if(!r.ok)throw Error((await r.json()).detail);
    before.src=URL.createObjectURL(file);after.src=URL.createObjectURL(await r.blob());
    msg.textContent=Math.round(performance.now()-t)+' ms round trip'}
    catch(e){msg.textContent=e.message}finally{pick.disabled=false}}</script>"""
