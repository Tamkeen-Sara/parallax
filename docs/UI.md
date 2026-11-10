# Web app design

The web app should look like an operations desk, not a demo: flat surfaces, thin rules, dense
readable tables and restrained colour. These are the rules from the implementation plan
(section 7) as they are built.

## Tokens and themes

Colour values are written in one file, `frontend/src/theme/themes.css`. Everything else uses
semantic tokens, so switching theme is one attribute on `<html>` and no component names a
colour. `frontend/src/theme/tokens.ts` lists the token names, the themes and the switcher.

| Token | Use |
| --- | --- |
| `surface`, `surface-raised`, `surface-sunk` | Page, panels, inset areas |
| `rule`, `rule-strong` | 1 px borders and dividers |
| `text`, `text-muted` | Body text and secondary text |
| `accent`, `accent-text` | Primary action and links; text on the accent and on strong status colours |
| `secondary` | Sage grey for quiet marks |
| `focus` | The keyboard focus ring |
| `severity-low`, `severity-medium`, `severity-high` | Event severity, always beside a word |
| `status-ok`, `status-warn`, `status-error` | System and decision status, always beside a word |
| `media-*` | Captions and backgrounds drawn on camera footage, the same in every theme |

Three themes: `parchment` (day, the default), `midnight` (night, for control rooms) and `ink`
(slides, posters and demos). The choice is kept in local storage and falls back to parchment.
The plan's ink accent `#c2571a` is only 3.8 to 1 on its surface, below the 4.5 rule for link
text, so the theme uses `#a3420f`. The default theme still needs the team's confirmation.

`python scripts/check_contrast.py` fails when a text pair is below 4.5 to 1 or a severity,
status or focus colour is below 3 to 1 against its surface. `tests/test_ui_tokens.py` runs it
and also fails on any colour literal outside the theme file.

## Type, space and shape

Page titles use Source Serif 4, interface text IBM Plex Sans and ids, hashes and times IBM Plex
Mono. All three are self hosted from npm packages under the SIL Open Font Licence; the app makes
no font request. The base size is 15 px with line height 1.5, the scale is 12, 13, 15, 18, 22 and
28, and tables use tabular figures with sticky headers. Spacing steps are 4, 8, 12, 16, 24 and 32.
Corners are 4 px, borders 1 px, and only menus cast a shadow. There are no gradients, glows or
glass effects.

## Layout

A left rail with six destinations: Live, Cases, Search, People, Activity and Admin. Annotators
and adjudicators also see Review. Search has two tabs, find a person and ask the agent. Admin
holds the model registry, training results, evaluation, the annotation study and system health
as tabs. The top bar holds the site, a camera filter that pages share, the theme switch and the
signed in pseudonym and role.

## Annotation review screen

The review screen (`frontend/src/pages/Review.tsx`) shows the item on the left and the proposal
with its written reason on the right. It is driven by the keyboard: A accept, E edit (a number
chooses the label, Enter saves), R reject, U unsure, Space play or pause, J and K step, N next, Z
undo, and ? shows or hides the key legend. It shows the position in the queue and the time on
the current item, never why an item was chosen and never which items are gold. In study
condition A it shows no proposal. Images come from the server with heads blurred. Every key press
and click is timed so the server can leave idle pauses out.

`npm test` in `frontend/` runs a keyboard only pass through ten items of each view against a mock
of the API.
