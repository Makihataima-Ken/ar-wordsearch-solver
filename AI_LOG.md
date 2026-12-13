# AI Assistance Log

Tool: Claude Code (Claude Fable 5.2). Every entry lists what was requested, what was accepted and what was rejected. Team members must be able to explain all accepted code without the assistant.

## Planning

- **Requested:** read the project description and write an implementation plan split by the tasks T1–T5, T6, B1, B2.
- **Accepted:** `docs/superpowers/plans/2026-12-13-ar-wordsearch-solver.md`.
- **Rejected:** the assistant's proposal to render letter templates with Pillow (offline). Decision by the team: no field-specific library at all, templates are generated from scratch.

## Task 0 — Project setup and test fixtures

- **Requested:** package skeleton, shared dataclasses, command-line parsing, letter templates without any font library, synthetic sheets and scenes with known ground truth for tests.
- **Accepted:**
  - `tools/ttf.py`: own TrueType reader (`cmap` formats 4 and 12, `loca`, `glyf` simple and composite glyphs), quadratic curves flattened to polygons, filled with `cv2.fillPoly`, 4x supersampling.
  - `tools/make_templates.py` → `ar_wordsearch/data/templates.npz` (A–Z, 9 fonts, 32×32).
  - `ar_wordsearch/glyphs.py::fit_glyph` (one normalization recipe for templates and reader).
  - `tests/synth.py`: sheet renderer and pinhole-camera scene with exact homography; ground truth for the two example sheets typed in by reading the images.
- **Rejected / corrected:** first baseline computation in `Font.render` reported a 1 px descent for `H` (off by one from the polygon boundary row); fixed after the test caught it.
- **To verify by the team:** `EXAMPLE_1_ROWS` / `EXAMPLE_2_ROWS` in `tests/synth.py` against the example images.
