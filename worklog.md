# Work log

One entry per finished task, newest at the bottom. Each entry gives the date and time, the task, and two
or three plain sentences on the problem and what was done about it, in conceptual terms rather than
code details.

## 2026-12-07 00:25 - F1 Persistent identities

Every time the server started, it forgot everyone and began numbering people from P1 again, so the
same person could get a different id after a restart and an old id could be handed to someone new.
Now the system saves what it knows about each person (how they look, how they walk, when and where
they were seen, who they walk with, and the id counter) and reloads it on start, so people keep their
ids and new people always get a number that was never used. Wiping the data is now a deliberate step
that asks for confirmation.

## 2026-12-07 01:16 - F1 follow-up: memory after a restart and replayed footage

Two gaps were left. After a restart, the background step that tidies up identities had forgotten the
individual sightings from before, and playing the same recording again made the system think each
person was in two places at once, so it gave them new ids. Now the old sightings are reloaded (the last
24 hours), and the system recognises a replay because it is the same camera, at the same moment, with
the person in the same place, so it reuses the stored id and records nothing twice.
