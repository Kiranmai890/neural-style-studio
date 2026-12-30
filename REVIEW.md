# A faster preview of one painting

The [blind comparison](https://kiranmai890.github.io/neural-style-studio/compare/) uses saved results from [five scenes](preview/study.json). The [timing study](preview/measurements.json) measures one photograph at two resolutions. They answer different questions.

To run the preview without a training checkpoint, install the main requirements and the optional packages below. The exported ONNX network is included. For a fresh training run, use `python student.py` before `--reuse` or `study.py`. Set `SKLEARN_IMAGES` to the directory containing the two [credited sample photos](docs/compare/study-credits.txt) when running the five-scene study.

The original 24 renders are unchanged. The student learns a single appearance from the Fuji and harbor Wave outputs at style weight 35 and step 120. See [credits](CREDITS.md) for the CC0 photographs and Hokusai scan, original project attribution and VGG source. The VGG checkpoint is external and is not included with the student.

Install the original requirements and onnx==1.24.0, onnxruntime==1.32.0, fastapi==0.168.5 and uvicorn==0.58.0. Run python student.py to train a new student and replace local preview outputs. Use python student.py --reuse for the saved wave.pt weights. The student uses 600 Adam updates with batches of four paired 80 px patches and pixel and edge losses. Seed 42 controls sampling and initialization. GPU training is not guaranteed bitwise repeatable. The saved benchmark reused the trained weights, so its training trace is null.

Only the five-layer feed-forward model is exported to dynamic-size ONNX. The comparator optimizes RGB pixels for 12 updates using frozen VGG features. Benchmark inputs are one held-out tiger photograph and the Wave style, widths 160 and 320. The device timings include a warm-up outside the samples and synchronization on CUDA. There are 30 student measurements and five iterative measurements per setting. The latter p95 is a rough indication. Allocated CUDA memory includes other resident tensors. No CPU peak memory measurement was collected.

At width 320 the student took about 15 ms on CPU and 56 ms on this RTX 3050. The iterative comparison took about 6.46 seconds and 450 ms respectively. ONNX CPU outputs agreed within 0.000001 maximum absolute error on the measured cases. The student has weaker style matching and lower content loss. These are feature-space measurements. The holdout is too small for a quality or human-preference claim.

Run python -m uvicorn preview_api:app --host 127.0.0.1 --port 8082. Open the root page to compare a local JPEG or PNG with an ONNX rendering. The preview limits uploads to 4 MiB and 8 megapixels, scales to a 640 px bounding box, and displays round-trip time. Files are processed in memory. Run python -m unittest check_preview for format, size, determinism and shape checks.
