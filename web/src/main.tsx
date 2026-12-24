// The starting point: puts the page from App.tsx into the empty shell in index.html.

import { createRoot } from "react-dom/client";
import App from "./App";
import "./style.css";

createRoot(document.getElementById("root")!).render(<App />);
