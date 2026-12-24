"""Export the trained model for the web page and check that it matches PyTorch.

Run from the project root, after:  pip install -r requirements-export.txt
Writes web/public/model.onnx, web/src/settings.json and results/web_check.json (the Python answers
that web/check.html compares the browser with).
"""

import hashlib
import json
from pathlib import Path

import onnx
import onnxruntime as ort
import torch

import model
from blur import VERY_BLURRY, blur_score
from organize_data import load, load_rejected

model.DEVICE = torch.device("cpu")   # compare like with like
ONNX_PATH = Path("web/public/model.onnx")
# The four test photos that were once shown as examples in the demo
FORMER_EXAMPLES = ["moon/open_commons_143439934", "potato/open_oi_1ec8d35b37cef3ba",
                   "potato/open_commons_112849327", "moon/open_commons_51974764"]


def prepare(path):
    """The same preparation as in web/src/model.ts."""
    img = load(path)
    img.thumbnail((512, 512))
    return img


def answer(p, threshold):
    """What the demo would say: moon, potato or not sure."""
    return model.CLASSES[int(p.argmax())] if p.max() >= threshold else "not sure"


def remove_debug_notes():
    """The exporter stores stack traces with local folder names. They must not be published."""
    exported = onnx.load(ONNX_PATH)
    graph = exported.graph
    for item in [exported, graph, *graph.node, *graph.value_info, *graph.input, *graph.output, *graph.initializer]:
        del item.metadata_props[:]
        item.doc_string = ""
    onnx.save(exported, ONNX_PATH)
    assert str(Path.home()).encode() not in ONNX_PATH.read_bytes()


def main():
    checksum = hashlib.sha256(model.MODEL_PATH.read_bytes()).hexdigest()
    net, threshold = model.load_model()
    torch.onnx.export(net, (torch.zeros(1, 3, 224, 224),), ONNX_PATH, dynamo=True, external_data=False,
                      input_names=["image"], output_names=["logits"])
    remove_debug_notes()
    settings = {"threshold": threshold, "veryBlurry": VERY_BLURRY}
    Path("web/src/settings.json").write_text(json.dumps(settings) + "\n")

    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    photos = sorted(Path("data/val").glob("*/*.jpg")) + [Path(f"data/test/{e}.jpg") for e in FORMER_EXAMPLES]
    expected, worst = [], 0
    for path in photos:
        img = prepare(path)
        torch_p = model.predict(net, [img])[0]
        logits = session.run(None, {"image": model.preprocess(img)[None].numpy()})[0]
        onnx_p = torch.from_numpy(logits)[0].softmax(0)
        worst = max(worst, (torch_p - onnx_p).abs().max().item())
        assert answer(torch_p, threshold) == answer(onnx_p, threshold), path
        expected.append({"path": str(path), "moon": torch_p[0].item(), "blur": blur_score(path)})
    assert worst < 1e-4, worst

    # Unpublished photos are only used to check the blur score
    rejected = load_rejected()
    for path in sorted(Path("raw/my_moon").iterdir()):
        if path.suffix.lower() in (".jpg", ".jpeg") and f"my_moon/{path.name}" not in rejected:
            expected.append({"path": str(path), "blur": blur_score(path)})
    Path("results/web_check.json").write_text(json.dumps(expected, indent=1))

    assert hashlib.sha256(model.MODEL_PATH.read_bytes()).hexdigest() == checksum
    print(f"{ONNX_PATH}: {ONNX_PATH.stat().st_size / 1e6:.1f} MB")
    print(f"{len(photos)} photos: same answers, largest probability difference {worst:.7f}")
    print(f"{len(expected)} Python answers saved, trained model unchanged ({checksum[:12]})")


if __name__ == "__main__":
    main()
