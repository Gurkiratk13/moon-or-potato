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
             "The Moon! 384,000&nbsp;km away and still not returning anyone's calls."],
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

DISCLAIMER = ("This model believes everything in the universe is either the Moon or a potato. "
              "Your cat is one of these. It will not be taking questions.")

EXAMPLES = {
    "examples/moon_over_hill.jpg": "Moon over a hill",
    "examples/dark_potatoes.jpg": "Potatoes in the dark",
    "examples/knobbly_potato.jpg": "Knobbly potato",
    "examples/the_one_that_fooled_it.jpg": "The one that fooled it",
}

CREDITS = """Example photos, resized:
[Moon over a hill](https://commons.wikimedia.org/wiki/File:Puesta_de_luna_llena_en_un_cerro_de_Jes%C3%BAs_Mar%C3%ADa,_Aguascalientes_05.jpg) by Luisalvaz, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) ·
[Potatoes in the dark](https://www.flickr.com/photos/realsmiley/3966434835) by Matthias Rhomberg, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) ·
[Knobbly potato](https://commons.wikimedia.org/wiki/File:Potato_with_green_spot_and_growing_potato_sprout.jpg) by Rollcloud, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) ·
[The one that fooled it](https://commons.wikimedia.org/wiki/File:Moon_rise_over_the_Mojave_-_panoramio.jpg) by Zzyzx, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0)"""


def result_html(title, note="", probabilities=None, blur=None):
    """The result area: a large verdict, then quiet bars and small print."""
    parts = [f"<h2>{title}</h2>"]
    if note:
        parts.append(f"<p class='note'>{note}</p>")
    for name, p in (probabilities or {}).items():
        parts.append(f"<div class='bar'><span>{name}</span><i><b style='width:{p:.1%}'></b></i>"
                     f"<span class='value'>{p:.0%}</span></div>")
    if blur is not None:
        extra = f"<strong>{random.choice(BLURRY)}</strong><br>" if blur < VERY_BLURRY else ""
        parts.append(f"<p class='blur'>{extra}Blur score {blur:.0f}. Below {VERY_BLURRY} is very blurry.</p>")
    return f"<div class='result' aria-live='polite'>{''.join(parts)}</div>"


def classify(path):
    """Return the result area for an uploaded image."""
    if path is None:   # the image was cleared
        return ""
    try:
        img = load(path)
        blur = blur_score(path)   # separate from the model, never changes its answer
    except Exception:
        return result_html("This file could not be read as an image.",
                           "It may still be a potato. Try a JPG or PNG.")
    img.thumbnail((512, 512))   # same preparation as in the final test
    moon, potato = predict(NET, [img])[0].tolist()
    best, confidence = ("Moon", moon) if moon >= potato else ("potato", potato)
    if confidence >= THRESHOLD:
        title, note = random.choice(VERDICTS[best]), ""
    else:
        title = f"Not sure. {random.choice(VERDICTS['not sure'])}"
        note = f"Best guess: {best}, but only {confidence:.0%} sure."
    return result_html(title, note, {"Moon": moon, "Potato": potato}, blur)


# --- Look: system font, one centred column, soft shadows, one blue accent ---------------------

BLUE = "#007AFF"
FONT = ["-apple-system", "BlinkMacSystemFont", "Helvetica Neue", "Arial", "sans-serif"]

theme = gr.themes.Base(font=FONT, font_mono=["ui-monospace", "Menlo", "monospace"]).set(
    body_background_fill="#fbfbfd", body_background_fill_dark="#000000",
    body_text_color="#1d1d1f", body_text_color_dark="#f5f5f7",
    body_text_color_subdued="#6e6e73", body_text_color_subdued_dark="#98989d",
    background_fill_primary="#ffffff", background_fill_primary_dark="#1c1c1e",
    background_fill_secondary="#f5f5f7", background_fill_secondary_dark="#2c2c2e",
    block_background_fill="#ffffff", block_background_fill_dark="#1c1c1e",
    block_border_width="0px", block_border_width_dark="0px", block_radius="22px",
    block_shadow="0 8px 40px rgba(0,0,0,0.06)", block_shadow_dark="none",
    border_color_primary="transparent", border_color_primary_dark="transparent",
    color_accent=BLUE, link_text_color=BLUE, link_text_color_dark=BLUE,
    loader_color=BLUE, loader_color_dark=BLUE,
)

CSS = """
.gradio-container { max-width: 640px !important; margin: 0 auto !important; padding: clamp(40px, 10vw, 80px) 24px 56px !important; }
.gradio-container .main { padding: 0 !important; }
.gradio-container .gap { gap: 28px; }
#intro { text-align: center; margin-bottom: 20px; }
#intro, #small-print { border-radius: 0; overflow: visible; }   /* rounded corners would clip the text */
#intro h1 { font-size: clamp(40px, 9vw, 56px); font-weight: 700; letter-spacing: -0.025em; line-height: 1.07; margin: 0 0 12px; }
#intro p { font-size: 19px; color: var(--body-text-color-subdued); margin: 0; }
#photo { overflow: hidden; }
#photo .icon-button-wrapper { top: 12px; right: 12px; border-radius: 980px; }

.result { text-align: center; padding: 8px 0; }
.result h2 { font-size: clamp(26px, 6vw, 32px); font-weight: 700; letter-spacing: -0.02em; line-height: 1.18;
             color: var(--body-text-color); margin: 0 auto 28px; max-width: 560px; text-wrap: balance; }
.result .note { font-size: 17px; color: var(--body-text-color-subdued); margin: -16px 0 28px; }
.result .bar { display: grid; grid-template-columns: 56px 1fr 44px; align-items: center; gap: 14px;
               max-width: 420px; margin: 10px auto; font-size: 14px; color: var(--body-text-color-subdued); text-align: left; }
.result .bar i { height: 6px; border-radius: 3px; background: var(--background-fill-secondary); overflow: hidden; }
.result .bar b { display: block; height: 100%; border-radius: 3px; background: #007AFF; }
.result .bar span { color: var(--body-text-color-subdued); }
.result .value { text-align: right; font-variant-numeric: tabular-nums; }
.result .blur { font-size: 13px; line-height: 1.6; color: var(--body-text-color-subdued); margin: 24px 0 0; }
.result .blur strong { font-size: 15px; font-weight: 600; color: var(--body-text-color); }

#examples .label { display: none; }
#examples .gallery { justify-content: center; gap: 8px; }
#examples .gallery-item { border: 0; border-radius: 980px; padding: 8px 16px; font-size: 14px; box-shadow: none;
                          color: #007AFF; background: var(--background-fill-secondary); }
#small-print { text-align: center; margin-top: 12px; }
#small-print p, #small-print a { font-size: 12px; line-height: 1.6; color: var(--body-text-color-subdued); }
#small-print p { margin: 0 0 14px; }
"""


# Uploaded photos are checked every 10 minutes and deleted once they are an hour old
with gr.Blocks(title="Moon or Potato?", analytics_enabled=False, delete_cache=(600, 3600)) as demo:
    gr.Markdown("# Moon or Potato?\nUpload a photo and learn the truth.", elem_id="intro")
    image = gr.Image(type="filepath", sources=["upload", "clipboard"], show_label=False, buttons=[],
                     placeholder="Drop a photo here, or click to choose one", height=380, elem_id="photo")
    # Pass the uploaded file on unopened, so classify() can answer unreadable files politely
    image.preprocess = lambda file: file.path if file else None
    result = gr.HTML()
    with gr.Column(elem_id="examples"):
        gr.Examples([[path] for path in EXAMPLES], image, example_labels=list(EXAMPLES.values()))
    gr.Markdown(f"{DISCLAIMER}\n\n{CREDITS}", elem_id="small-print")
    image.change(classify, image, result, api_name="classify", show_progress="hidden")

if __name__ == "__main__":
    # Only reachable from this computer, and no history of past uploads is kept in the browser
    demo.launch(server_name="127.0.0.1", share=False, run_history=False, footer_links=[], theme=theme, css=CSS)
