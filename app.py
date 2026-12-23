"""Moon or Potato? A local web demo.  Run from the project root:  python app.py"""

import os
import random
import sys

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # no usage statistics
sys.path.insert(0, "scripts")

import gradio as gr

import verdicts
from blur import VERY_BLURRY, blur_score
from model import load_model, predict
from organize_data import load

NET, THRESHOLD = load_model()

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
    if probabilities:
        bars = [f"<div class='bar'><span>{name}</span><i><b style='width:{p:.1%}'></b></i>"
                f"<span class='value'>{p:.0%}</span></div>" for name, p in probabilities.items()]
        parts.append(f"<div class='bars'>{''.join(bars)}</div>")
    if blur is not None:
        if blur < VERY_BLURRY:
            text = f"{random.choice(verdicts.VERY_BLURRY)} Blur score {blur:.0f}."
        else:
            text = f"Blur score {blur:.0f} (below {VERY_BLURRY} is very blurry)"
        parts.append(f"<p class='blur'>{text}</p>")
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
        title, note = random.choice(verdicts.MOON if best == "Moon" else verdicts.POTATO), ""
    else:
        title = random.choice(verdicts.NOT_SURE)
        note = f"Not sure. Best guess: {best}, but only {confidence:.0%} sure."
    return result_html(title, note, {"Moon": moon, "Potato": potato}, blur)


# --- Look: system font, one white card, soft shadow, blue only for buttons and links -----------

FONT = ["-apple-system", "BlinkMacSystemFont", "Helvetica Neue", "sans-serif"]

# Colours are (light, dark) pairs. Gradio switches between them with the system setting.
COLOURS = {
    "body_background_fill": ("#f5f5f7", "#000000"),
    "body_text_color": ("#1d1d1f", "#f5f5f7"),
    "body_text_color_subdued": ("#6e6e73", "#98989d"),
    "background_fill_primary": ("#ffffff", "#1c1c1e"),      # the card
    "background_fill_secondary": ("#e8e8ed", "#2c2c2e"),    # pills and empty bars
    "border_color_primary": ("#d2d2d7", "#48484a"),         # the dashed upload border
    "block_background_fill": ("transparent", "transparent"),
    "block_border_width": ("0px", "0px"),
    "block_shadow": ("none", "none"),
    "link_text_color": ("#007AFF", "#007AFF"),
    "color_accent": ("#007AFF", "#007AFF"),
}
theme = gr.themes.Base(font=FONT).set(
    **{name: light for name, (light, dark) in COLOURS.items()},
    **{f"{name}_dark": dark for name, (light, dark) in COLOURS.items() if name != "color_accent"},
    block_radius="0px", block_padding="0px",
)

CSS = """
.gradio-container { max-width: 688px !important; margin: 0 auto !important; padding: 64px 24px 48px !important; }  /* 640px + side margins */
.gradio-container .main { padding: 0 !important; }
.gradio-container .gap { gap: 0; }
.gradio-container .block { overflow: visible !important; }

#intro { text-align: center; margin-bottom: 40px; }
#intro h1 { font-size: min(48px, 12vw); font-weight: 700; letter-spacing: -0.02em; line-height: 1.08; margin: 0 0 12px; }
#intro p { font-size: 19px; line-height: 1.4; color: var(--body-text-color-subdued); margin: 0; }

/* The card and the upload area. The dashed border is only there while it is empty. */
#card { background: var(--background-fill-primary); border-radius: 24px; padding: 32px; box-shadow: 0 8px 40px rgba(0, 0, 0, 0.06); }
#photo { border: 0 !important; border-radius: 18px; }
#photo:not(:has(.image-frame)) { border: 1.5px dashed var(--border-color-primary) !important; }
#photo button.upload-container:not(.hidden) { height: 300px !important; cursor: pointer; }
#photo .upload-container, #photo .image-frame { width: 100% !important; max-height: none; }
#photo .image-frame img { display: block; width: 100%; height: auto; max-height: 560px; object-fit: cover; border-radius: 18px; }
#photo .icon-wrap { color: var(--body-text-color-subdued); width: 32px; margin: 0 auto 12px; }
#photo .wrap p { font-size: 28px; font-weight: 700; letter-spacing: -0.02em; color: var(--body-text-color); margin: 0; }
#photo .wrap p::after { content: "or click to choose one"; display: block; font-size: 15px; font-weight: 400;
                        letter-spacing: 0; color: var(--body-text-color-subdued); margin-top: 6px; }
#photo .icon-button-wrapper { top: 12px; right: 12px; padding: 0; border: 0; background: none; box-shadow: none; }
#photo .icon-button { width: 28px; height: 28px; border-radius: 50%; color: #fff !important; background: rgba(0, 0, 0, 0.5) !important; }

.result { text-align: center; padding-top: 40px; animation: fade-in 0.4s ease-out; }
@keyframes fade-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.result h2 { font-size: 32px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; color: var(--body-text-color);
             margin: 0; text-wrap: balance; }
.result .note { font-size: 17px; color: var(--body-text-color-subdued); margin: 12px 0 0; }
.result .bars { max-width: 440px; margin: 28px auto 0; }
.result .bar { display: grid; grid-template-columns: 56px 1fr 44px; align-items: center; gap: 14px; margin-top: 10px; text-align: left; }
.result .bar span { font-size: 15px; color: var(--body-text-color-subdued); }
.result .bar i { height: 6px; border-radius: 3px; background: var(--background-fill-secondary); overflow: hidden; }
.result .bar b { display: block; height: 100%; border-radius: 3px; background: var(--body-text-color); }
.result .bar .value { text-align: right; font-variant-numeric: tabular-nums; }
.result .blur { font-size: 13px; line-height: 1.5; color: var(--body-text-color-subdued); margin: 20px 0 0; text-wrap: balance; }

#examples { margin-top: 40px; }
#examples .label { display: none; }
#examples .gallery { justify-content: center; gap: 8px; }
#examples .gallery-item { border: 0; border-radius: 980px; padding: 8px 14px; box-shadow: none; background: var(--background-fill-secondary); }
#examples .gallery-item * { padding: 0; font-size: 14px; line-height: 1.4; color: #007AFF; }

#small-print { text-align: center; margin-top: 40px; }
#small-print p { font-size: 12px; line-height: 1.6; color: var(--body-text-color-subdued); margin: 0 0 10px; text-wrap: balance; }
#small-print a { font-size: 12px; color: #007AFF; text-decoration: none; }
"""


# Uploaded photos are checked every 10 minutes and deleted once they are an hour old
with gr.Blocks(title="Moon or Potato?", analytics_enabled=False, delete_cache=(600, 3600)) as demo:
    gr.Markdown("# Moon or Potato?\nUpload a photo and learn the truth.", elem_id="intro")
    with gr.Column(elem_id="card"):
        image = gr.Image(type="filepath", sources=["upload"], show_label=False, buttons=[],
                         placeholder="Drop a photo", elem_id="photo")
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
