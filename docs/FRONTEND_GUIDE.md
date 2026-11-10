# Parallax web app: what every screen does

This guide is for team members who did not build the web app. It lists each role, each screen that
role can open, what the screen is for, and where its data comes from. The code lives in
`frontend/src`; the routes are in `frontend/src/App.tsx` and the side menu is in
`frontend/src/shell.tsx`.

## How access works

Every account has one or more roles: operator, annotator, adjudicator or admin. Sign up creates a
pending account with no role. An admin approves it and chooses the roles in Admin, Users.

Two checks keep roles apart, and both must agree:

1. The browser hides screens that the account's own roles do not open, and shows a "Not part of your
   role" page if someone types the address anyway.
2. The server checks the role again on every request (`ROUTE_ROLES` in `parallax/api/auth.py`). A
   hidden screen is never the only protection. A test (`test_route_roles_keep_each_role_to_its_own_screens`)
   pins the table.

An admin may open every desk screen and every admin screen. An admin does not get another
person's annotation queue: My work and Review belong to annotators, Adjudicate to adjudicators.
Admins follow annotation from Admin, Annotation.

The home page (the logo, top left) is open to everyone, signed in or not. The page you land on
after signing in is: admin, Admin overview; operator, Live; annotator, My work; adjudicator,
Adjudicate. Your name, top right, opens Profile and access, which lists what your roles can open.

## Operator: the live desk

The operator watches the campus and answers questions. These screens need the live pipeline
running (`parallax serve`).

| Screen | What it is for |
|---|---|
| Live | The camera wall and the alert queue, sorted by severity. Acknowledge an alert here. |
| Cases | Each case is the reasoning agent's write up of an uncertain event, with every sentence tied to evidence. Open one to read it, replay it from the log, or correct the verdict. |
| Event page | One alert: its evidence frames, the tracklets involved and what the cascade decided. Reached from Live or a case. |
| Search | Find a person by description ("red kameez, backpack"). Results are tracklets, never names. |
| Ask | Ask the agent a question in plain words. The answer cites the evidence it used, or says it cannot tell. |
| People | The pseudonymous identities (P17 and so on) the system has built across cameras and days. |
| Identity page | One identity: where and when it was seen, with a trajectory over the days. |
| Activity | A summary per camera per time window, plus one entry per person seen, each linked to a frame. |

## Annotator: labelling

Annotators review the machine's proposals. They never see how an item was chosen or whether it is a
hidden check item.

| Screen | What it is for |
|---|---|
| My work | Your assigned studies, how far along you are, and a Start or Continue button. |
| Review | One item at a time. See "Using the review screen" below. |

### Using the review screen

There is one list of choices: the labels, then "Not sure". When the machine made a proposal it
is already highlighted.

* Press Enter to accept what is highlighted. To change it, press Up or Down and then Enter. With
  the mouse, click a choice and press Confirm (double click saves at once). Tab moves between
  the buttons.
* Choosing a different label than the proposal counts as correcting it. "Not sure" sends the item
  to an adjudicator.
* For pairs, both tracklets are playable. Press Space or click a picture to play, Left and Right
  to step. The pictures are the crops the model kept for each track, not full video frames.
* A decision opens the next item straight away. Undo last, at the top, reverses the previous one.

### The facts next to a pair of tracklets

A pair is two stretches of one person's footage, and the question is "same person or different
people?". The screen explains each fact in place. In short:

* How alike they look is the model's appearance match from 0 to 1. It is an opinion, so check it
  with your eyes.
* Time between the two sightings is how long after the first track ended the second began.
* Same camera says whether both come from one camera.
* Visible at the same moment says whether the two overlap in time. One person cannot be in two
  places at once, so an overlap on different cameras points to two different people.
* Length of each tracklet warns you when there is very little footage to compare.

## Adjudicator

| Screen | What it is for |
|---|---|
| Adjudicate | Items two annotators labelled differently. You see the evidence only, choose the final label, and it settles the item. |

## Admin

| Screen | What it is for |
|---|---|
| Overview | Accounts waiting for approval and the system at a glance. |
| Users | Approve sign ups, change roles, create accounts, issue password resets. |
| Models | The model registry: every bundle, its licence tag and the gate that must pass before it is promoted. |
| Training results | Metrics from Kaggle training runs, shown per module. |
| Evaluation | Start evaluation suites from the browser and read the reports. |
| Annotation study | Agreement between annotators, speed, and results by study condition. |
| System health | Event log integrity (the hash chain), server status, cost and latency per stage. |

## Why faces are not blurred for annotators

Annotators are lab members working on the lab workstation, and judging whether two crops show the
same person needs the face and the head to be visible. Blurring made the task harder without
adding protection that the sign in, the role checks and the event log do not already give. Blurring
is still available as a switch: set `annotation.blur_faces: true` in the site file. Parallax still
never recognises a face, never stores a name and never leaves the lab network.
