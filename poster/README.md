# Poster

48 × 36 in landscape, for the 11-768 poster session (SCS poster printing takes PDF only, 36 or 42 in wide media, at least 0.5 in margins).

Rebuild the PDF, from the repo root:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer --print-to-pdf="$PWD/poster/poster_with_fonts.pdf" "file://$PWD/poster/poster.html"
gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -r4800 -dNoOutputFonts -dCompatibilityLevel=1.7 -dAutoRotatePages=/None \
  -sColorConversionStrategy=RGB -sProcessColorModel=DeviceRGB \
  -dDownsampleColorImages=false -dDownsampleGrayImages=false -dAutoFilterColorImages=false -dAutoFilterGrayImages=false \
  -dColorImageFilter=/FlateEncode -dGrayImageFilter=/FlateEncode \
  -sOutputFile=poster/poster.pdf poster/poster_with_fonts.pdf
rm poster/poster_with_fonts.pdf
```

- `poster.html`: the layout, every word and every picture (inline SVG). Sizes are in inches and points, so the browser view is the print.
- Ghostscript turns the text into outlines (`-dNoOutputFonts`), so no viewer or printer can change the letter shapes. `-r4800` keeps the curves smooth.
- `figures/cmu_logo.png` and `figures/agents_scotty.webp`: the two logos in the header.
- Every number on the poster is in FINDINGS.md. The robots in the pictures are a sketch, not real agents.
- `experiments/plot_poster.py` drew the charts of an earlier version of the poster; this version does not use them.
