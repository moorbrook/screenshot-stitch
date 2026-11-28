# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["paddlepaddle==3.3.1", "paddle2onnx==2.1.0", "onnx", "onnxruntime==1.32.0", "onnx-graphsurgeon", "sympy", "opencv-python-headless", "pyyaml", "numpy", "rapidfuzz", "einops", "shapely", "pyclipper", "requests", "tqdm", "packaging", "typing-extensions"]
# ///
"""Export locally trained PP-OCRv6 weights for the offline ONNX runtime."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import paddle
import paddle2onnx
from train import ScreenRecognizer, model_config, stock_symbols


class Heatmap(paddle.nn.Layer):
    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, image):
        return self.native(image)["maps"]


def detector_onnx(model, output, spec):
    # Paddle 3.3.1 serializes nearest-neighbor scale factors as doubles.
    # Paddle2ONNX 2.1.0 expects floats in this array. The integers used by
    # RepLKFPN are represented exactly in both types.
    with TemporaryDirectory(prefix="det-export-", dir=output.parent) as staging:
        prefix = Path(staging) / "inference"
        model = paddle.jit.to_static(model, input_spec=[spec], full_graph=True)
        paddle.jit.save(model, str(prefix))
        program = json.loads(prefix.with_suffix(".json").read_text())
        scales = 0
        for region in program["program"]["regions"]:
            for block in region["blocks"]:
                for op in block["ops"]:
                    if not op["#"].endswith(".nearest_interp"):
                        continue
                    for attr in op["A"]:
                        if attr["N"] != "scale":
                            continue
                        values = attr["AT"]["D"]
                        for value in values:
                            if value["D"] not in (2, 4, 8):
                                raise ValueError(
                                    "unexpected detector interpolation factor"
                                )
                            value["#"] = "0.a_f32"
                            scales += 1
        if scales != 12:
            raise ValueError(f"expected 12 interpolation factors, got {scales}")
        converter = prefix.with_name("converter.json")
        converter.write_text(json.dumps(program))
        paddle2onnx.export(
            model_filename=str(converter),
            params_filename=str(prefix.with_suffix(".pdiparams")),
            save_file=str(output),
            opset_version=17,
            deploy_backend="onnxruntime",
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("det", "rec"))
    cli.add_argument("upstream", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--stock", type=Path)
    cli.add_argument("--vocabulary", type=Path)
    cli.add_argument("--size", choices=("tiny", "small"), default="tiny")
    args = cli.parse_args()
    paddle.set_device("cpu")
    if args.kind == "det" and args.size != "tiny":
        cli.error("only the recognizer supports --size small")
    model_type, config = model_config(args.upstream, args.kind, args.size)
    architecture = config["Architecture"]
    if args.kind == "det":
        native = model_type(architecture)
        native.set_state_dict(paddle.load(str(args.checkpoint)))
        model = Heatmap(native)
        spec = paddle.static.InputSpec([None, 3, None, None], "float32", name="image")
    else:
        if not args.stock or not args.vocabulary:
            cli.error("recognizer export requires --stock and --vocabulary")
        stock = stock_symbols(args.upstream, config)
        architecture["Head"]["out_channels_list"] = {
            "CTCLabelDecode": len(stock),
            "NRTRLabelDecode": len(stock) + 3,
        }
        symbols = json.loads(args.vocabulary.read_text())
        model = ScreenRecognizer(
            model_type(architecture), symbols, stock, paddle.load(str(args.stock))
        )
        model.set_state_dict(paddle.load(str(args.checkpoint)))

        # RapidOCR supplies the CTC blank at index 0 and the space at the end.
        order = [i for i, ch in enumerate(symbols) if ch != " "] + [symbols.index(" ")]
        layer = model.projection
        layer.weight.set_value(layer.weight.numpy()[:, order])
        layer.bias.set_value(layer.bias.numpy()[order])
        spec = paddle.static.InputSpec([None, 3, 48, None], "float32", name="image")

    model.eval()
    for layer in model.sublayers():
        if hasattr(layer, "rep") and not getattr(layer, "is_repped", False):
            layer.rep()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "det":
        detector_onnx(model, args.output, spec)
    else:
        paddle.onnx.export(
            model, str(args.output.with_suffix("")), input_spec=[spec], opset_version=17
        )
    graph = onnx.load(args.output)
    if args.kind == "rec":
        onnx.helper.set_model_props(
            graph, {"character": "\n".join(symbols[i] for i in order[1:-1])}
        )
        onnx.save(graph, args.output)
    onnx.checker.check_model(graph)


if __name__ == "__main__":
    main()
