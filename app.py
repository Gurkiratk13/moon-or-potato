"""Moon or Potato? A local web demo.  Run from the project root:  python app.py"""

import os
import random
import sys

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # no usage statistics
sys.path.insert(0, "scripts")

import gradio as gr

from blur import VERY_BLURRY, blur_score
from model import load_model, predict
from organize_data import load

NET, THRESHOLD = load_model()

VERDICTS = {
    "Moon": ["Behold! The Moon. Tides rise, wolves howl, and no butter is required.",
             "It is the Moon. Astronauts have walked on it. Nobody has mashed it.",
             "The Moon! 384,000 km away and still not returning anyone's calls."],
    "potato": ["This is a potato. One small step for man, one giant leap for mash.",
               "Potato. Humble. Starchy. Controls no tides whatsoever.",
               "The prophecy was true: it is a potato. Fetch the butter."],
    "not sure": ["The council is divided. It could be the Moon. It could be lunch.",
                 "The model has stared into the void, and the void was vaguely round.",
                 "Science has no answer today. Do not land on it. Do not fry it."],
}

BLURRY = ["This photo is so blurry it has achieved potato status.",
          "Photographed, apparently, by a potato.",
          "Focus is a journey. This photo has not set off yet."]

DISCLAIMER = ("*This model believes everything in the universe is either the Moon or a potato. "
              "Your cat is one of these. It will not be taking questions.*")

EXAMPLES = {
    "examples/moon_over_hill.jpg": "Moon over a hill",
    "examples/dark_potatoes.jpg": "Potatoes in the dark",
    "examples/knobbly_potato.jpg": "Knobbly potato",
    "examples/the_one_that_fooled_it.jpg": "The one that fooled it",
}

CREDITS = """Example photos (resized):
[Moon over a hill](https://commons.wikimedia.org/wiki/File:Puesta_de_luna_llena_en_un_cerro_de_Jes%C3%BAs_Mar%C3%ADa,_Aguascalientes_05.jpg) by Luisalvaz, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) ·
[Potatoes in the dark](https://www.flickr.com/photos/realsmiley/3966434835) by Matthias Rhomberg, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) ·
[Knobbly potato](https://commons.wikimedia.org/wiki/File:Potato_with_green_spot_and_growing_potato_sprout.jpg) by Rollcloud, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) ·
[The one that fooled it](https://commons.wikimedia.org/wiki/File:Moon_rise_over_the_Mojave_-_panoramio.jpg) by Zzyzx, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0)"""


def classify(path):
    """Return the verdict text, the class probabilities and the blur text for an uploaded image."""
    if path is None:   # the image was cleared
        return "", None, ""
    try:
        img = load(path)
        blur = blur_score(path)   # separate from the model, never changes its answer
    except Exception:
        return "## This file could not be read as an image.\nIt may still be a potato. Try a JPG or PNG.", None, ""
    img.thumbnail((512, 512))   # same preparation as in the final test
    moon, potato = predict(NET, [img])[0].tolist()
    best, confidence = ("Moon", moon) if moon >= potato else ("potato", potato)
    if confidence >= THRESHOLD:
        verdict = f"## {random.choice(VERDICTS[best])}"
    else:
        verdict = f"## Not sure. {random.choice(VERDICTS['not sure'])}\nBest guess: {best}, but only {confidence:.0%} sure."
    blur_text = f"**Blur score: {blur:.0f}** (lower is blurrier, below {VERY_BLURRY} is very blurry)"
    if blur < VERY_BLURRY:
        blur_text += f"\n### {random.choice(BLURRY)}"
    return verdict, {"Moon": moon, "potato": potato}, blur_text


# Uploaded photos are checked every 10 minutes and deleted once they are an hour old
with gr.Blocks(title="Moon or Potato?", analytics_enabled=False, delete_cache=(600, 3600)) as demo:
    gr.Markdown("# Moon or Potato?\nUpload a photo and learn the truth.")
    image = gr.Image(type="filepath", sources=["upload", "clipboard"], label="Your photo", height=360)
    # Pass the uploaded file on unopened, so classify() can answer unreadable files politely
    image.preprocess = lambda file: file.path if file else None
    verdict = gr.Markdown()
    probabilities = gr.Label(label="Probabilities", num_top_classes=2, show_heading=False)
    blur_meter = gr.Markdown()
    gr.Examples([[path] for path in EXAMPLES], image, example_labels=list(EXAMPLES.values()))
    gr.Markdown(CREDITS)
    gr.Markdown(DISCLAIMER)
    image.change(classify, image, [verdict, probabilities, blur_meter], api_name="classify")

if __name__ == "__main__":
    # Only reachable from this computer, and no history of past uploads is kept in the browser
    demo.launch(server_name="127.0.0.1", share=False, run_history=False)
