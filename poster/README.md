# Poster

48 × 36 in landscape, for the 11-768 poster session (SCS poster printing takes PDF only, 36 or 42 in wide media, at least 0.5 in margins).

Rebuild, from the repo root:

```bash
UV_PROJECT_ENVIRONMENT=~/.venvs/ai_agent_final uv run python experiments/plot_poster.py
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer --print-to-pdf="$PWD/poster/poster.pdf" "file://$PWD/poster/poster.html"
```

- `poster.html`: the layout and every word; sizes are in inches and points, so the browser view is the print.
- `figures/*.svg`: drawn at print size by `experiments/plot_poster.py` from the same `results/` CSVs as FINDINGS.md.
- `figures/repo_qr.svg`: QR code of https://github.com/HaolingPu/AI_Agent_Final, made once with the `qrcode` package (`qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, border=0)`).
