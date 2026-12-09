import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
// Fonts are self hosted from npm packages (SIL Open Font Licence); the app makes no font requests.
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/source-serif-4/400.css";
import "@fontsource/source-serif-4/400-italic.css";
import "@fontsource/source-serif-4/600.css";
import "./theme/themes.css";
import "./styles.css";
import "./site.css";
import "./landing.css";
import "./expressive.css";
import "./theme/shell.css";
import App from "./App";
import { applyTheme, storedTheme } from "./theme/tokens";
import { ErrorBoundary } from "./components/ErrorBoundary";

// The theme is chosen on the profile page; apply the stored choice before the first paint.
applyTheme(storedTheme());

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </ErrorBoundary>
  </StrictMode>,
);
