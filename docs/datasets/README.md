# Evaluation datasets and model fixtures

For raw JPEG/PNG classification sources, explicit preprocessing, path safety, quantization eligibility, and verified fixture scope, see [Image classification datasets](IMAGES.md).

## UCI Optical Recognition of Handwritten Digits

The evaluation adapter uses the official UCI `optdigits.tes` held-out split (1,797 examples). The UCI page identifies the collection as CC BY 4.0 and cites E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits*, DOI [10.24432/C50P49](https://doi.org/10.24432/C50P49). Attribute the dataset to the authors and UCI Machine Learning Repository when redistributing it. The related `optdigits.tra` split is kept separate and is not read by the baseline evaluator.

The adapter contract is [`uci-optdigits8-to-mnist28-v1.json`](uci-optdigits8-to-mnist28-v1.json). Each source row contains 64 row-major values in [0,16] followed by the digit label. The evaluator normalizes by 16 and applies half-pixel bilinear 8x8-to-28x28 resizing with edge clamping. This resampled UCI task is cross-domain relative to the ONNX Model Zoo MNIST model; results must be labeled with this dataset and preprocessing ID and must not be compared to the model card's MNIST validation figure.

The supported model is the ONNX Model Zoo MNIST classifier, pinned by SHA-256 in the preprocessing specification. Its [model README](https://github.com/onnx/models/blob/main/validated/vision/classification/mnist/README.md) identifies the 1x1x28x28 float32 input and MIT licensing for the model source. This repository does not redistribute the downloaded model file; it is a local evaluation fixture. The hash pin restricts this adapter to the exact single-file model whose full ONNX file size is measured; models with other hashes are rejected, avoiding false external-data size claims. Verify model provenance and license notices again before packaging or redistribution.

Downloaded models and datasets belong in ignored `build/evaluation-fixtures/` during development. QuantForge itself does not download them.
