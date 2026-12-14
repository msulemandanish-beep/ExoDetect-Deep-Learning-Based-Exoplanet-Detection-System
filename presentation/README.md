# ExoDetect Interactive Presentation

Self-contained HTML slide presentation for **ExoDetect — Deep Learning-Based Exoplanet Detection System** (AIC380, BS Computer Science, COMSATS University Islamabad, Attock Campus, Fall 2026).

Works completely **offline** with zero external web requests, backends, or build steps.

---

## How to Open & Present

### Option 1 — Open Directly in Any Browser (Recommended)
1. Navigate to `presentation/` in Windows File Explorer.
2. Double-click **`exodetect_presentation.html`** (opens in Chrome, Edge, or Firefox directly via `file://`).
3. Press **`F`** to enter projector fullscreen mode.

### Option 2 — Local Static Server (Optional)
```powershell
python -m http.server 8080 --directory presentation
# Open http://localhost:8080/exodetect_presentation.html
```

### Live Demonstration Handoff
If demonstrating the live application immediately after the final **Live Application Demonstration** screen:
```powershell
# From the repository root in another terminal window before presenting:
.\.venv\Scripts\python.exe -m streamlit run app.py
# Switch browser tabs to http://localhost:8501 when ready for the live demo.
```

---

## Keyboard Controls & Presenter HUD

| Key / Control | Action |
|---|---|
| `Right Arrow` / `Space` / `PageDown` | Next slide |
| `Left Arrow` / `PageUp` | Previous slide |
| `Home` / `End` | Jump to first slide (`01 / 12`) / last screen (`LIVE DEMO`) |
| `F` | Toggle browser fullscreen mode |
| `R` | Replay active slide entrance / SVG & orbit animations |
| `G` or click `01 / 12` badge | Open interactive Slide Overview grid |
| `?` or `H` | Toggle Keyboard Controls help overlay |
| `Esc` | Close active overlay / zoom preview (or exit fullscreen) |
| Click screenshot thumbnail | Zoom screenshot cleanly for projector readability |

---

## Deck Structure (12 Content Slides + Live Demo Screen)

- **Slide 01:** Title — *ExoDetect: Deep Learning-Based Exoplanet Detection System*
- **Slide 02:** Introduction — *Are We Alone in the Universe?*
- **Slide 03:** Scientific Concept — *A Planet Beyond Our Solar System*
- **Slide 04:** Detection Physics — *The Transit Method* (live animated star/orbit/brightness sync)
- **Slide 05:** Starlight Signature — *A Planet Leaves a Signature in Starlight* (progressive light curve)
- **Slide 06:** The Detection Challenge — *Not Every Brightness Dip Is a Planet*
- **Slide 07:** Our Solution — *Introducing ExoDetect*
- **Slide 08:** Data Source — *Powered by NASA Kepler Observations* (official NASA mission imagery + actual 201-bin Kepler sample curve)
- **Slide 09:** Workflow — *From Light Curves to Predictions* (5-stage animated sequence)
- **Slide 10:** Product Features — *Explore. Predict. Understand.* (real application screenshots)
- **Slide 11:** Results — *Comparing Five Deep Learning Models* (actual held-out test metrics from `experiments/lab4_test_results.csv`)
- **Slide 12:** Conclusion — *Exploring the Universe Through Data* (*Thank You / Questions?*)
- **Demo Screen:** *Let's Explore ExoDetect — Live Application Demonstration*

---

## Local Assets & Credits

- `assets/page1_home.png`, `assets/page2_detection.png`, `assets/page3_analytics.png`, `assets/shap_case_1.png`: Genuine ExoDetect application & SHAP figures from this repository.
- `assets/nasa_deep_field.jpg`: Public-domain NASA/ESA Hubble eXtreme Deep Field imagery (`GSFC_20171208_Archive_e001651`).
- `assets/nasa_kepler_k2_mission.jpg`: Public-domain NASA/Ames/JPL-Caltech Kepler Space Telescope illustration (`PIA18904`).

> **Scientific Note:** ExoDetect predicts **Planet Candidate (`PC`)** vs. **Non-Planet Candidate (`Non-PC`)** screening probabilities and does **not** confirm planetary discoveries. This university project uses public NASA Kepler DR24 data and is not affiliated with or endorsed by NASA.
