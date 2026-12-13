# Annotation guidelines for the ground truth

This is the instruction sheet for people who label the sampled windows of the first two weeks of campus
footage (`parallax data sample`). The labels it produces are the answer key that every later score is measured
against, so two people following this sheet should give the same answer. Version 0.1, to be revised after the
pilot. The label types and allowed values come from `docs/LABELS.md` and `parallax/core/labels.py`; if the two
ever disagree, the code is right and this sheet is corrected.

## Rules for every label type

1. **Work only on the lab machine.** Do not copy, export, photograph or screenshot footage, crops or labels.
2. **No names.** Never write the name of a person, even if you recognise them. People are only ever pseudonymous
   ids such as P17. Do not try to work out who someone is.
3. **Describe what you see, not what you think.** Never label emotion, intent or guilt. "Running" is a label.
   "Looks angry" is not.
4. **Unsure is a valid answer.** Where a choice says `cannot_tell` or `unknown`, use it. A wrong confident label
   is worse than an honest "unsure", because it silently lowers every score built on it.
5. **Label the window you are given.** Do not label outside it, and do not skip a camera of the window.
6. **Machine suggestions are only suggestions.** A pre-filled box or label is yours to correct. Accepting without
   looking is not allowed; some items are hidden checks with known answers, and your agreement with them is
   measured.
7. **Ask, do not guess.** If this sheet does not cover a case, write it in the notes box. Those notes become the
   next version of this sheet.

## 1. Person boxes and tracks (CVAT)

- Draw one box around every person in the frame who is at least about a quarter visible. Include the whole
  visible body, head to feet, and keep the box tight.
- Set `visibility` to `visible` (nothing blocks them), `partly_hidden` (up to about half blocked) or
  `mostly_hidden` (more than half blocked).
- One person keeps one track for as long as they stay in the camera's view. If the tool's track switches to
  another person, fix it. If a person leaves and comes back inside the same clip, join the tracks.
- Two people overlapping: keep two boxes. If you cannot separate them at all for a few frames, keep both boxes
  and set both to `mostly_hidden`.
- Do not box reflections, posters or people on a screen.
- Bags and similar items get an `object` box with an `object_class` only when an anomaly label depends on them
  (for example an abandoned object). Otherwise skip them.

## 2. Same person across cameras and days (identity pairs, Review screen)

You see two small image sets of a person from different places or days. Choose one:

- `same`: you are confident it is one person. Use clothes, build, bag, how they walk and where they came from.
- `different`: you are confident they are two people.
- `cannot_tell`: the evidence is too weak, for example far away, dark, or only the back of both.
- `bad_tracklet`: one of the sets contains more than one person.
- `not_a_person`: one or both sets show an object, for example a fire hydrant or a parked bicycle. Choose this even
  when the other set is a person, and even when both sets show the same object.

A person who changed clothes between days is still `same` only if something else proves it, such as walking out of
the same door in a continuous recording. Otherwise use `cannot_tell`. Never use faces. The images are masked and
the task is to be done without them.

## 3. Tracklet purity

A tracklet is one automatic track. Mark it `pure` if it follows one person the whole time. If not, mark it
impure and give the frames where it switches to a different person.

## 4. Clothing attributes

Fill the menus from `docs/LABELS.md`: upper type and colour, lower type and colour, outer layer, head covering,
carried item and coverage level.

- Colour is one common colour word. Use the lighting you see, and write `dark` where black and navy cannot be
  told apart.
- `coverage_level` is about how much of the body is covered by clothing: `open`, `partial` or `full`. This is
  recorded only to check that the system performs equally across groups. It is never used to decide anything
  about a person.
- Use `other` only when no menu choice fits, and say what it is in the notes.

## 5. Descriptions (for search)

Write one or two plain sentences that an operator might say to find this person, for example "a tall man in a
white shalwar kameez carrying a black backpack". Local clothing words are welcome. Describe only what is visible:
clothes, colours, bags, build, height compared with others. No names, no guesses about age, religion or
background, no remarks about attractiveness.

## 6. Anomalies

Mark the start and end of each event and pick one class from `docs/LABELS.md`: `fall`, `fight`,
`abandoned_object`, `loitering`, `climbing_or_trespass`, `running`, `crowd_gathering_or_surge` or `unknown`. Give
a severity of `low`, `medium` or `high`, and add the people involved if you can.

- A fall is a person ending up low on the ground. Sitting down quickly or bending to pick something up is not a
  fall.
- Running counts where walking is usual. Running late for class in the corridor is still `running`, with `low`
  severity. The system decides separately whether it matters.
- Mark windows where nothing unusual happens as `normal`. These are as important as the events.
- If it looks wrong but fits no class, use `unknown` and describe it in one sentence.
- Do not guess a reason. "A student is running" is a label. "A student is running because they are late" is not.

## 7. Search queries (written by the team, not from footage)

Write short queries the way an operator would, with a time and place, and list every person in the data who
matches. Include queries with no match. For those, the correct system answer is to say it found nothing.

## 8. Session facts

For each timetabled class in a tier A window: when the class actually started and ended (it may differ from the
timetable), how many people are in the room every five minutes, and whether anything unusual stopped the class.

## Pilot, agreement and release

1. **Pilot.** Three people label the same small batch (about 20 windows). We compare the answers, rewrite every
   rule where they disagreed, and repeat until the main labels agree.
2. **Double labelling.** At least 10 percent of the real windows are labelled independently by a second person.
   Agreement is measured with Cohen's kappa. We aim for 0.7 or more on identity and anomaly labels and report the
   number whatever it is.
3. **Adjudication.** A third person decides each disagreement. Their decision is the final label.
4. **Hidden checks.** About 5 percent of items have a known answer and are not marked as checks.
5. **Freeze.** When labelling ends, the set is frozen with a version id and a hash. The frozen set is used only to
   measure. It is never used to train a model.
