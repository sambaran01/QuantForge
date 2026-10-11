# Image classification datasets

QuantForge's image adapter prepares labeled JPEG and PNG samples for the existing typed evaluation and Autopilot pipeline. It is a classification input adapter; it does not claim general object detection, segmentation, OCR, or multimodal support.

## Sources and labels

- **Class folders:** `root/class_name/image.jpg`. Class names are sorted case-insensitively with a stable case-sensitive tie-break, then mapped to integer labels. Image paths are traversed in stable relative-path order.
- **CSV manifests:** configurable path and label columns (defaults: `image_path`, `label`). Relative paths resolve against `image_root` (default: manifest directory). Absolute paths are accepted only when they remain under the configured root. This containment check also rejects traversal and symlink escapes.
- The dataset fingerprint includes ordered image contents and, for manifests, the manifest bytes. Missing paths fail inspection; corrupt images fail preparation. No invalid sample is silently skipped.

## Explicit preprocessing

Preprocessing is supplied as `image_preprocessing` in the dataset configuration. It requires exactly one of `resize: [height,width]` or `resize_shortest_side: integer`, plus `color: rgb|grayscale`, `layout: nchw|nhwc`, and `dtype: float32|uint8`. `resize_shortest_side` preserves the decoded aspect ratio and requires `center_crop` to define a fixed model input shape. Optional settings include `center_crop`, `interpolation: nearest|bilinear|bicubic|lanczos`, `scale: none|zero_one`, and per-channel `mean`/`std` arrays. For float32, `zero_one` divides values by 255 before normalization. Uint8 permits only unscaled bytes and identity normalization.

Editable presets are `mnist` (grayscale, mean 0, std 1) and `imagenet` (RGB, ImageNet channel mean/std). A preset supplies defaults; its resize and other settings still need explicit values. QuantForge never infers color, scale, or normalization from ONNX tensor dimensions. Model input name, dtype, rank, and static dimensions are validated against the resulting tensor contract.

Image tensors are currently materialized under the existing dataset preparation bounds (100,000 rows and 512 MiB of prepared tensor data). The decoder rejects source images above 40 megapixels. Folder and manifest preparation can check a cooperative cancellation marker between samples. Calibration and held-out membership are deterministically split and kept disjoint; the calibration contract refers only to preprocessed calibration samples.

For a classifier whose output indices differ from the source folder order, set `label_mapping` explicitly to map every observed folder or manifest class name to its model output index. Both materialized and streaming preparation reject missing, duplicate, negative, and out-of-range mappings. The streaming preprocessing identity includes this mapping. A source with an established train/validation split still needs separate train calibration and validation evaluation manifests; the default single-source preparation split does not infer that provenance.

## Quantization compatibility

Static QDQ INT8 calibration is eligible only for compatible models accepted by the existing quantization path, including a single float32 image input and quantizable supported operators. Successful inference alone does not imply quantization eligibility. Quantized graph validation, candidate evaluation, and Autopilot benchmarking use the actual ONNX Runtime CPU worker. Unsupported models and strategies retain explicit ineligibility reasons. Dynamic quantization is not claimed for the tested image fixtures.

## Verified fixtures and limits

Automated real ONNX Runtime coverage includes:

- A compact RGB NCHW Conv+Flatten CNN with dynamic batch and JPEG/PNG class-folder samples. It completed FP32 baseline, static QDQ calibration, candidate inference/evaluation, and Autopilot comparison. The tiny synthetic fixture's 1.0 accuracy is a functional result, not a practical model-quality benchmark.
- A structurally different grayscale NCHW Conv+GlobalAveragePool+Flatten+Gemm CNN. Value checks cover grayscale/RGB conversion, NCHW/NHWC ordering, center crop, normalization, scaling, and uint8 preservation; static QDQ candidate inference is executed on held-out files. Synthetic bright/dark labels are functional test labels only.
- A CSV image manifest with relative and absolute paths beneath an explicit image root, JPEG and PNG files, deterministic class mapping, and actual ONNX Runtime inference.

The desktop Autopilot configuration includes image-folder selection, CSV-manifest mode, optional manifest-root selection, editable preprocessing JSON, typed model contract, local configuration save/restore, and cancellation. Automated frontend and Tauri backend checks are not equivalent to interactive packaged GUI verification. The packaged CLI and bundled worker path are separately tested; users should consult `STATE.md` for the exact release result and manual GUI checklist.
