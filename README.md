# TrayScan

TrayScan records native photographs of a flat specimen tray. It keeps the stated origin, detector samples and native support mask instead of filling gaps in the source files. Two passes must already be aligned on the same raster.

Run `docker compose up --build -d` and open `http://127.0.0.1:8243/`. To build offline, use a local Python 3.11 image and the pinned wheels in `.wheelhouse/`. The Compose volume preserves source pictures, point readings and reviews.

- Import a pass with its native measurement mask, or open the synthetic P-3 tray.
- Mark a small rectangle in **Tray window ledger**, choose whether that fixed window is saved for **Coverage only** or **Point-by-point comparison**, set the recorded same-site light tolerance and save it.
- On a separate pass, open **Tray pair review**. **Saved tray window** reopens the fixed native rectangle with its saved purpose and uses the true saved first capture as the other input.
- **Coverage only** requires every original pixel in the window to be measured at least once, and every pixel measured by both photographs to stay within the saved light tolerance. Complementary missing pixels may fill each other; measured conflict still fails verification and is reported at its original position.
- **Point-by-point comparison** requires both photographs to measure the whole fixed window. Every original signed difference (repeat minus first) is kept, and true differences beyond the tolerance stay confirmed and exportable.
- Verify the saved finding for its recorded purpose. Only then is the matching artifact offered: **Download native coverage map** (Boolean detector mask) or **Download paired measurements** (signed differences on pairs present in both captures).
- **Tray reference patch ledger** and **Tray reference patch repeat** measure a separate surface patch.

The example images are procedural. The coverage map describes measured presence; it does not synthesize a photograph or align separate frames. A repeat never rewrites the saved window, and one capture record cannot serve as both passes.
