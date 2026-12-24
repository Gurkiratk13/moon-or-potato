// The page itself: title, upload card, verdict, bars and small print.

import { useEffect, useRef, useState, type DragEvent } from "react";
import { blurScore } from "./blur";
import { decode } from "./image";
import { loadModel, predictMoon } from "./model";
import settings from "./settings.json";
import verdicts from "./verdicts.json";

/** Everything shown under the photo. A question mark means that part can be missing. */
interface Result {
  title: string; // the big verdict
  note?: string; // the grey line below it
  moon?: number; // the probability of the Moon, from 0 to 1
  blurLine?: string;
}

const model = loadModel(); // starts downloading as soon as the page opens

/**
 * Pick a random message.
 *
 * @param list The messages to choose from.
 * @returns One of them.
 */
function pick(list: string[]): string {
  const position = Math.floor(Math.random() * list.length);
  return list[position];
}

/**
 * Write a probability as a percentage.
 *
 * @param p A number from 0 to 1.
 * @returns Text such as "72%".
 */
function percent(p: number): string {
  return `${Math.round(p * 100)}%`;
}

/**
 * Open the photo, measure its blur, ask the model and choose the messages.
 *
 * @param file The file the visitor chose.
 * @returns What to show on the page.
 */
async function classify(file: File): Promise<Result> {
  // 1. Open the photo and measure how blurry it is
  let img, blur;
  try {
    img = await decode(file);
    blur = blurScore(img);
  } catch {
    return {
      title: "This file could not be read as an image.",
      note: "It may still be a potato. Try a JPG or PNG.",
    };
  }

  // 2. Ask the model. It may still be downloading, so wait for it first
  const moon = await predictMoon(await model, img);
  const isMoon = moon >= 0.5;
  const confidence = Math.max(moon, 1 - moon);

  // 3. Choose the verdict
  let title: string;
  let note: string | undefined;
  if (confidence < settings.threshold) {
    title = pick(verdicts.notSure);
    note = `Not sure. Best guess: ${isMoon ? "Moon" : "potato"}, but only ${percent(confidence)} sure.`;
  } else if (isMoon) {
    title = pick(verdicts.moon);
  } else {
    title = pick(verdicts.potato);
  }

  // 4. Choose the blur line
  let blurLine = `Blur score ${blur.toFixed(0)} (below ${settings.veryBlurry} is very blurry)`;
  if (blur < settings.veryBlurry) {
    blurLine = `${pick(verdicts.veryBlurry)} Blur score ${blur.toFixed(0)}.`;
  }
  return { title, note, moon, blurLine };
}

/**
 * One probability bar.
 *
 * @param label The name in front of the bar.
 * @param value How full the bar is, from 0 to 1.
 */
function Bar({ label, value }: { label: string; value: number }) {
  return (
    <div className="bar">
      <span>{label}</span>
      <i>
        <b style={{ width: `${value * 100}%` }} />
      </i>
      <span className="value">{percent(value)}</span>
    </div>
  );
}

/** The whole page. React runs this again whenever something on the page changes. */
export default function App() {
  // "State" is what the page remembers. Changing it redraws the page
  const [modelState, setModelState] = useState<"loading" | "ready" | "failed">("loading");
  const [photo, setPhoto] = useState<string>(); // address of the photo shown in the card
  const [result, setResult] = useState<Result>();
  const input = useRef<HTMLInputElement>(null);
  const latest = useRef(0); // so a slow answer never replaces a newer one

  // Find out when the model has finished downloading
  useEffect(() => {
    model.then(
      () => setModelState("ready"),
      () => setModelState("failed"),
    );
  }, []);

  // Free the memory of the previous photo when a new one is shown
  useEffect(() => {
    return () => {
      if (photo) URL.revokeObjectURL(photo);
    };
  }, [photo]);

  /**
   * Show a photo and its verdict, or clear the page.
   *
   * @param file The chosen photo. Leave it out to clear the page.
   */
  async function choose(file?: File) {
    const turn = ++latest.current;
    setResult(undefined);
    setPhoto(file && URL.createObjectURL(file));
    if (input.current) input.current.value = ""; // allows choosing the same file again
    if (!file) return;
    try {
      const answer = await classify(file);
      if (turn === latest.current) setResult(answer);
    } catch {
      setModelState("failed");
    }
  }

  /**
   * Handle a photo that is dropped anywhere on the page.
   *
   * @param event What was dropped, as reported by the browser.
   */
  function drop(event: DragEvent) {
    event.preventDefault(); // otherwise the browser would open the photo itself
    const file = event.dataTransfer.files[0];
    if (file) choose(file);
  }

  // Files that are not images have a message but no probability
  const unreadable = result && result.moon === undefined;

  // What the page looks like. The parts in { } are filled in by the code above
  return (
    <main onDragOver={(event) => event.preventDefault()} onDrop={drop}>
      <header>
        <h1>Moon or Potato?</h1>
        <p>Upload a photo and learn the truth.</p>
      </header>

      <section className="card">
        {photo && !unreadable ? (
          <div className="photo">
            <img src={photo} alt="Your photo" />
            <button className="remove" aria-label="Remove photo" onClick={() => choose()}>
              <svg viewBox="0 0 12 12" aria-hidden="true">
                <path d="M2 2l8 8M10 2l-8 8" />
              </svg>
            </button>
          </div>
        ) : (
          <button className="drop" onClick={() => input.current?.click()}>
            <strong>Drop a photo</strong>
            <span>or click to choose one</span>
          </button>
        )}
        <input ref={input} type="file" accept="image/*" hidden onChange={(event) => choose(event.target.files?.[0])} />
      </section>

      <div aria-live="polite">
        {modelState === "failed" ? (
          <p className="status">The model could not be loaded. Check your connection and reload the page.</p>
        ) : (
          modelState === "loading" && <p className="status">Loading the model (45 MB, only slow the first time)…</p>
        )}
        {result && (
          <section className="result">
            <h2>{result.title}</h2>
            {result.note && <p className="note">{result.note}</p>}
            {result.moon !== undefined && (
              <div className="bars">
                <Bar label="Moon" value={result.moon} />
                <Bar label="Potato" value={1 - result.moon} />
              </div>
            )}
            {result.blurLine && <p className="blur">{result.blurLine}</p>}
          </section>
        )}
      </div>

      <footer>
        <p>
          This model believes everything in the universe is either the Moon or a potato. Your cat is one of these. It
          will not be taking questions.
        </p>
        <p>Your photo never leaves your device. Everything runs in your browser.</p>
      </footer>
    </main>
  );
}
