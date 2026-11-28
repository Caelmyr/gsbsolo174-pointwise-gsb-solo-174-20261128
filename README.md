# TrayScan

TrayScan records native photographs of a flat specimen tray. It keeps the stated origin, detector samples and native support mask instead of filling gaps in the source files. Two passes must already be aligned on the same raster.

Run `docker compose up --build -d` and open `http://127.0.0.1:8243/`. To build offline, use a local Python 3.11 image and the pinned wheels in `.wheelhouse/`. The Compose volume preserves source pictures, point readings and reviews.

- Import a pass with its native measurement mask, or open the synthetic P-3 tray.
- Mark a small rectangle in **Tray window ledger**, set the recorded same-site light tolerance and save it.
- On a separate pass, open **Tray pair review**. **Saved tray window** reopens the fixed native rectangle and uses the true saved first capture as the other input.
- **Download native coverage map** returns a Boolean detector mask. **Download paired measurements** returns the original signed light differences on samples present in both captures, including recorded changes. Windows of up to 7,000 pixels support both artifacts.
- **Tray reference patch ledger** and **Tray reference patch repeat** measure a separate surface patch.

The example images are procedural. The coverage map describes measured presence; it does not synthesize a photograph or align separate frames.
