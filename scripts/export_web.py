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
    """Prepare a photo in the same way as web/src/model.ts.

    Args:
        path: The photo file.

    Returns:
        The image, at most 512 pixels on its longest side.
    """
    img = load(path)
    img.thumbnail((512, 512))
    return img


def answer(p, threshold):
    """Turn probabilities into what the web page would say.

    Args:
        p: The Moon and potato probabilities.
        threshold: Below this confidence the answer is "not sure".

    Returns:
        "moon", "potato" or "not sure".
    """
    if p.max() < threshold:
        return "not sure"
    return model.CLASSES[int(p.argmax())]


def remove_debug_notes():
    """Remove the notes the exporter leaves in the file. They contain folder names from this computer,
    which must not be published. The model's answers stay the same.
    """
    exported = onnx.load(ONNX_PATH)
    graph = exported.graph
    for item in [exported, graph, *graph.node, *graph.value_info, *graph.input, *graph.output, *graph.initializer]:
        del item.metadata_props[:]
        item.doc_string = ""
    onnx.save(exported, ONNX_PATH)
    assert str(Path.home()).encode() not in ONNX_PATH.read_bytes()


def file_checksum(path):
    """Calculate a file's checksum: a code that changes completely if even one byte changes.

    Args:
        path: The file.

    Returns:
        The checksum, as 64 letters and digits.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_model(net):
    """Save the network in the ONNX format, which web browsers can run.

    Args:
        net: The trained network.
    """
    example = torch.zeros(1, 3, 224, 224)   # one empty image, only to show the input size
    torch.onnx.export(net, (example,), ONNX_PATH, dynamo=True, external_data=False,
                      input_names=["image"], output_names=["logits"])


def compare_models(net, threshold):
    """Check that the exported model gives the same answers as the original.

    Args:
        net: The original trained network.
        threshold: Below this confidence the answer is "not sure".

    Returns:
        Two things: Python's answers for every photo, and the largest difference in probability.
    """
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    photos = sorted(Path("data/val").glob("*/*.jpg"))
    photos += [Path(f"data/test/{name}.jpg") for name in FORMER_EXAMPLES]

    expected, worst = [], 0
    for path in photos:
        img = prepare(path)
        # Ask both versions of the model the same question
        torch_p = model.predict(net, [img])[0]
        logits = session.run(None, {"image": model.preprocess(img)[None].numpy()})[0]
        onnx_p = torch.from_numpy(logits)[0].softmax(0)

        # "assert" stops the program if something is not true
        assert answer(torch_p, threshold) == answer(onnx_p, threshold), path
        worst = max(worst, (torch_p - onnx_p).abs().max().item())
        expected.append({"path": str(path), "moon": torch_p[0].item(), "blur": blur_score(path)})
    assert worst < 1e-4, worst
    return expected, worst


def unpublished_blur_scores():
    """Calculate the blur score of the unpublished Moon photos. They are not used for anything else here.

    Returns:
        A list with the path and blur score of each photo.
    """
    rejected = load_rejected()
    scores = []
    for path in sorted(Path("raw/my_moon").iterdir()):
        if path.suffix.lower() in (".jpg", ".jpeg") and f"my_moon/{path.name}" not in rejected:
            scores.append({"path": str(path), "blur": blur_score(path)})
    return scores


def main():
    """Export the model, check it, and save Python's answers for web/check.html."""
    checksum = file_checksum(model.MODEL_PATH)
    net, threshold = model.load_model()

    export_model(net)
    remove_debug_notes()
    settings = {"threshold": threshold, "veryBlurry": VERY_BLURRY}
    Path("web/src/settings.json").write_text(json.dumps(settings) + "\n")

    expected, worst = compare_models(net, threshold)
    print(f"{ONNX_PATH}: {ONNX_PATH.stat().st_size / 1e6:.1f} MB")
    print(f"{len(expected)} photos: same answers, largest probability difference {worst:.7f}")

    expected += unpublished_blur_scores()
    Path("results/web_check.json").write_text(json.dumps(expected, indent=1))
    assert file_checksum(model.MODEL_PATH) == checksum
    print(f"{len(expected)} Python answers saved, trained model unchanged ({checksum[:12]})")


if __name__ == "__main__":
    main()
