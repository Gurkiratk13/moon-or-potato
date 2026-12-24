import { useEffect, useRef, useState, type DragEvent } from "react";
import { blurScore } from "./blur";
import { decode } from "./image";
import { loadModel, predictMoon } from "./model";
import settings from "./settings.json";
import verdicts from "./verdicts.json";

interface Result {
  title: string;
  note?: string;
  moon?: number;
  blurLine?: string;
}

const model = loadModel(); // starts downloading as soon as the page opens
const pick = (list: string[]) => list[Math.floor(Math.random() * list.length)];
const percent = (p: number) => `${Math.round(p * 100)}%`;

/** Decode the photo, score its blur, ask the model and choose the messages. */
async function classify(file: File): Promise<Result> {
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
  const moon = await predictMoon(await model, img);
  const isMoon = moon >= 0.5;
  const confidence = Math.max(moon, 1 - moon);
  const sure = confidence >= settings.threshold;
  return {
    title: pick(!sure ? verdicts.notSure : isMoon ? verdicts.moon : verdicts.potato),
    note: sure
      ? undefined
      : `Not sure. Best guess: ${isMoon ? "Moon" : "potato"}, but only ${percent(confidence)} sure.`,
    moon,
    blurLine:
      blur < settings.veryBlurry
        ? `${pick(verdicts.veryBlurry)} Blur score ${blur.toFixed(0)}.`
        : `Blur score ${blur.toFixed(0)} (below ${settings.veryBlurry} is very blurry)`,
  };
}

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

export default function App() {
  const [modelState, setModelState] = useState<"loading" | "ready" | "failed">("loading");
  const [photo, setPhoto] = useState<string>(); // address of the photo shown in the card
  const [result, setResult] = useState<Result>();
  const input = useRef<HTMLInputElement>(null);
  const latest = useRef(0); // so a slow answer never replaces a newer one

  useEffect(() => {
    model.then(
      () => setModelState("ready"),
      () => setModelState("failed"),
    );
  }, []);
  useEffect(() => () => void (photo && URL.revokeObjectURL(photo)), [photo]);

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

  function drop(event: DragEvent) {
    event.preventDefault();
    if (event.dataTransfer.files[0]) choose(event.dataTransfer.files[0]);
  }

  const unreadable = result && result.moon === undefined;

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
