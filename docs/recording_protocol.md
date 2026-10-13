# Data collection guide

This is the data collection behind every result in the paper except latency.
Each participant records one scripted session. Every instruction ("look at the
left mirror", "close your eyes", "cover your left eye") fixes the ground truth
for that stretch of video, so nobody has to label frames by hand afterwards.

## At a glance

| | |
|---|---|
| Participants | **15** (minimum 12; fewer than 6 makes any paired test impossible) |
| Your time per participant | ~35 min: consent 10, setup 5, recording 13, wrap-up 5 |
| Recorded per participant | ~11 min of video plus two short pauses, ~20,000 frames at 30 fps |
| Camera and light | Basler ace2 with the **NIR illuminator on in every session**, same settings for everyone |
| Disk | ~4–6 GB per session (the dry run tells you exactly) |
| After each participant | extraction (15–25 min, unattended), then the quality check (1 min) |
| After the last participant | one command runs the whole evaluation (about a day on the laptop CPU) |

What one participant contributes:

| | Per participant | 12 participants | 15 participants |
|---|---|---|---|
| Eye images for the classifier (every 5th frame, both eyes) | ~6,000 | ~72,000 | ~90,000 |
| – open | ~4,200 | 50k | 63k |
| – sunglasses | ~1,000 | 12k | 15k |
| – occluded (hand or phone) | ~470 | 5.7k | 7.1k |
| – closed | ~265 | 3.2k | 4.0k |
| Long eye closures (3 s; should raise an alarm) | 5 | 60 | 75 |
| Short eye closures (0.7 s; should not) | 5 | 60 | 75 |
| Closures with one eye covered | 6 | 72 | 90 |
| Zone glances | 18 + 6 with sunglasses | 288 | 360 |

For comparison, the current dataset is 520 images of one person from a
3-minute colour-webcam session.

| Experiment | Uses | Ground truth |
|---|---|---|
| E1 Eye-state classifier | all segments, both eyes | instructed visible class per eye |
| E2 Conformal coverage, ACI | same crops, in time order | same |
| E3 Eye-pair fusion | one eye covered (open, then closed behind the cover); both covered; sunglasses | instructed open/closed state of the hidden eye |
| E4 Cockpit zones | 6 zones × 3 cued glances, plus road | instructed zone |
| E5 Alarms | long and short closures, closures behind one covered eye, distraction glances, head turns | instructed events |

---

## Lighting: NIR in every session

**Use the NIR illuminator in every main session, in the same position, at the
same power, with the same exposure and gain for every participant.**

**Why:**
- **Consistency.** If lighting changes between participants, the
  cross-validation, which tests on unseen participants, also tests unseen
  lighting without saying so. Results then mix up "new person" with "new light".
- **Realism.** Production driver-monitoring cameras work with active NIR
  illumination, day and night.
- **Daylight.** In a car, sunlight changes constantly. A close NIR illuminator
  with a short exposure keeps the face lit the same way. An NIR band-pass filter
  on the lens, matched to the illuminator's wavelength, removes most of the
  daylight. If you have one, use it for every session.

**Rules:**
1. **One camera for everything.** The existing 520 images come from a colour
   webcam. Record every new session with the Basler and never mix in webcam
   sessions; the classifier is retrained on the new data anyway.
2. **Fix exposure and gain** in `.env`. Never use auto. Find values in the dry
   run that give a well-lit face without saturated skin, then keep them for
   everyone.
3. **Keep the ambient light as similar as you can**: same place, similar time
   of day. Describe it in `--lighting`, e.g.
   `--lighting "NIR 850nm on, garage, daylight through windows"`.
4. **Eye safety.** NIR is invisible, so the blink reflex does not protect
   against it. Use a commercial illuminator rated as eye-safe at your working
   distance (IEC 62471, exempt group or risk group 1), never a home-built LED
   array. Put the illuminator's datasheet in the ethics application.
5. **Check the sunglasses under NIR (dry run, step 16).** Many sunglass lenses
   let NIR through, so the camera may see the eye behind them. The protocol
   assumes the eye *cannot* be read behind the sunglasses. Choose a pair through
   which the eye is not visible on the preview. If every pair you have is
   see-through under NIR, tell me before recording: the labels of the
   sunglasses block would then have to be open/closed instead of "sunglasses".

The optional second session (Phase 6) is the exception: the NIR stays on, but
the ambient light changes on purpose.

---

## Phase 0 — Paperwork (start now; it can take weeks)

1. **Ethics application** to the faculty's ethics committee. State:
   - the purpose, and the procedure: about 35 minutes, following spoken
     instructions in a parked car or mock-up;
   - that face video is recorded under eye-safe NIR light (attach the
     illuminator datasheet);
   - pseudonymous codes (S01, S02, …);
   - storage on an encrypted disk, and the retention period;
   - the right to withdraw;
   - the risk: none beyond briefly closing or covering the eyes in a
     stationary vehicle.
2. **Consent form**, two copies, with a **separate checkbox**: "I agree that
   cropped eye images (not my whole face) may be published with the research
   data." This decides the paper's data availability statement.
3. **Participant log** (paper or spreadsheet), stored apart from the data. It
   holds code ↔ name, consent signed, date, glasses, the eye-image publication
   checkbox, and notes. **Names never appear in file names, commands or
   `--notes`.**

## Phase 1 — Recruit

4. Aim for:
   - roughly half women and half men;
   - ages spread from the 20s to the 60s;
   - **4–5 people who drive with their own clear glasses**;
   - as much variety in eye shape and skin tone as you can find;
   - preferably licensed drivers, since they glance at mirrors naturally.
5. Each participant brings **their own phone**: it lies in their lap for the
   "phone" glances and covers one eye in two of the occlusion blocks.
6. Book **45-minute slots**. Four or five participants per half-day gets 15
   done in 3–4 half-days.

## Phase 2 — Set up the station (once)

7. **Location.** A **parked car** is preferred: engine off, parking brake on,
   the same car for everyone. Its mirrors, speedometer, centre screen and lap
   are the real zones.
   - In a **lab mock-up**, put markers for the 6 zones (rear-view mirror, left
     and right mirror, speedometer, centre screen, lap).
   - Measure their positions from the driver's seat of a real car.
   - Do **not** place them at the angles in `spherical_gaze.py`, or the zone
     experiment becomes circular.
8. **Camera.**
   - Basler on the steering column or dashboard, 60–80 cm from the face,
     facing the driver.
   - Fix it firmly and **mark its position with tape**.
   - Between participants, adjust the seat, never the camera.
9. **NIR illuminator** next to the camera, aimed at the face. Mark its position
   with tape too.
10. **`.env`** in the project folder:
    ```
    USE_BASLER_CAMERA=1
    BASLER_EXPOSURE_US=<value from the dry run>
    BASLER_GAIN=<value from the dry run>
    ```
11. **Laptop.**
    - Plugged into power: on battery it slows down and drops frames.
    - Loud enough for the participant to hear the cues.
    - Screen visible to you.
12. **Storage.** An encrypted external disk (BitLocker) with at least 100 GB free.
13. **Language.** The cues are spoken in English by default (26 short
    sentences). To use Croatian:
    ```
    .venv\Scripts\python.exe src\data_collection\record_session.py --subject S00 --export-cues cues.csv
    ```
    - Record each sentence in `cues.csv` as `<cue_id>.wav`, for example in
      `data\cues_hr\`.
    - Add `--cue-audio-dir data\cues_hr` to every recording command.
    - Use the same recordings for every participant.

## Phase 3 — Dry run on yourself (S00, ~20 min)

14. Record the short version:
    ```
    .venv\Scripts\python.exe src\data_collection\record_session.py --subject S00 --quick --consent-confirmed --setup "dry run" --lighting "NIR on, ..."
    ```
15. While it runs, check:
    - you can hear every cue and both tones (high = do it now, low = back to the road);
    - the status line stays at **25 fps or more**;
    - your face stays inside the preview during mirror glances and shoulder turns.
16. **Sunglasses check:** at the sunglasses pause, put on the pair you plan to
    use and look at the preview. You should **not** be able to see the eye
    through the lens (see Lighting, rule 5).
17. Extract and check:
    ```
    .venv\Scripts\python.exe src\data_collection\extract_session.py data\sessions\S00\session_1
    .venv\Scripts\python.exe src\data_collection\check_session.py data\sessions\S00\session_1
    ```
    - The check warns that S00 is a dry run; that is expected.
    - Everything else should be PASS.
    - Open `extracted\qc_contact_sheet.png` (see Phase 5).
    - Note the size of `video.avi` to confirm the disk estimate.
18. Move S00 out of `data\sessions\`. It is a pilot, not part of the dataset.

## Phase 4 — Each participant (~35 min)

Printable checklist (print one per participant):

```
Participant code: S__   Date: ________   Session: 1
[ ] Disk has > 10 GB free; laptop on power; camera and illuminator on their tape marks
[ ] Consent signed (2 copies); eye-image publication box: yes / no
[ ] Code entered in the participant log
[ ] Seat adjusted as for driving; own glasses on if they drive with them   glasses: none / clear
[ ] Phone in their lap
[ ] Preview: both eyes visible and sharp (moved the seat, not the camera)
[ ] Briefing read aloud
[ ] Recording started; SPACE pressed when ready
[ ] Pause 1: sunglasses handed over, SPACE        [ ] Pause 2: sunglasses back, SPACE
Incidents (time and what happened): ______________________________________
[ ] Thanked; asked whether any instruction was unclear: ________________
[ ] Extraction run   [ ] Quality check: PASS / WARN / FAIL   [ ] Contact sheet looked at
[ ] Session folder backed up to the encrypted disk
```

19. **Welcome** the participant, explain the study, get the consent form
    signed, and give them the next code (S01, S02, …).
20. **Seat** adjusted as for driving; their own glasses on if they drive with
    them; phone in their lap.
21. **Preview check:** both eyes visible and sharp. If not, move the seat, not
    the camera.
22. **Read the briefing aloud:**
    > "You will hear short instructions. A high beep means *do it now*; a low
    > beep means *look back at the road*. When you are asked to look at a mirror,
    > the speedometer, the centre screen or your phone, move your head the way you
    > naturally would while driving. When you are asked to close your eyes, keep
    > them closed until the low beep. When you are asked to cover one eye, with
    > your hand or your phone, keep both eyes open behind it unless you are told
    > to close them. Halfway through I'll hand you sunglasses. It takes about
    > twelve minutes, and I won't talk during the recording."
23. **Start the recording** (use `--glasses clear` for glasses wearers):
    ```
    .venv\Scripts\python.exe src\data_collection\record_session.py --subject S01 --consent-confirmed --glasses none --lighting "NIR 850nm on, garage, daylight" --setup "parked car, steering column, 70 cm"
    ```
    Press **SPACE** when the participant is seated and ready.
24. **During the recording:**
    - Stay silent; talking changes how people move.
    - Watch the preview for the face leaving the frame.
    - If the participant laughs, sneezes or misunderstands something,
      **don't stop**. Write the time and what happened on the checklist.
25. **Pause 1:** hand over the sunglasses, wait until they are on, press SPACE.
    **Pause 2:** take them back, press SPACE.
26. **Only if something serious happens** (the camera is bumped, or the
    participant must leave): press **Q twice**. Everything recorded so far is
    kept. Record again later with `--session 2`.
27. **Thank them**, and ask whether any instruction was unclear.

## Phase 5 — After each participant: extract and check

28. **Extract** (15–25 min, unattended):
    ```
    .venv\Scripts\python.exe src\data_collection\extract_session.py data\sessions\S01\session_1
    ```
    Don't run it while another participant is recording: it uses the CPU and
    can make the recorder drop frames. Run it in a gap, or for all sessions at
    the end of the day.
29. **Quality check** (1 min):
    ```
    .venv\Scripts\python.exe src\data_collection\check_session.py data\sessions\S01\session_1
    ```
    It also writes `extracted\qc.json`.
30. **Look at the contact sheet** `extracted\qc_contact_sheet.png`. It has one
    row of sample eye images per label, each tagged L or R. Every row must show
    what its label says:
    - **open_visible:** open eyes;
    - **closed:** closed eyes;
    - **occluded:** a hand or phone over the eye;
    - **sunglasses:** a dark lens with no visible eye.

    A row that shows something else means the labels and the video don't line
    up, or the participant didn't follow the script.
31. **Back up** the session folder to the encrypted disk.
32. **Track progress** at any time. This checks every session and prints the
    dataset totals so far:
    ```
    .venv\Scripts\python.exe src\data_collection\check_session.py "data\sessions\*\session_*"
    ```

What each check means, and what to do:

| Check | FAIL / WARN means | What to do |
|---|---|---|
| recording | aborted early, or a `--quick` dry run | If much is missing, record again as `--session 2` |
| frame rate | below 20 fps (FAIL) or 25 fps, or dropped frames | Laptop on power, close other programs, no extraction during recordings |
| face | face found in less than 90% (FAIL) or 95% of frames | Camera angle or distance; record again |
| eye mapping | the eye mapping flips between frames | Rare; tell me |
| closures | eyes not visibly closed in the long closures | Look at the contact sheet. If the participant misunderstood, record again; otherwise note it |
| glances | head barely moved (under 3°) for some zones | Information only: some people glance with their eyes. Note it; don't record again |
| glances | left and right mirror on the same side | Check the mirror positions and the camera mounting; tell me |
| blinks | over 15% of open-eye frames look like blinks | Squinting or a steep camera angle; look at the contact sheet |
| labels | fewer eye images than expected | Usually follows an abort or lost face; see the other checks |

## Phase 6 — Optional: second session under different light (5–6 participants)

33. Record the same participants a second time with the NIR still on but a
    different ambient light, for example at night or in a dark garage
    (`--session 2 --lighting "NIR 850nm on, dark garage"`). This is the
    distribution-shift test for the online conformal threshold (ACI). It
    strengthens the paper but is not required.

## Phase 7 — After the last participant

34. Run the whole evaluation:
    ```
    .venv\Scripts\python.exe run_cv.py --folds 5 --seeds 0 1 2
    ```
    - It builds 5 folds by participant, so everyone is tested exactly once.
    - It trains 15 models, calibrates each, and replays every test
      participant's session through all the method variants.
    - Expect about a day unattended on the laptop CPU; a GPU is much faster.
    - It can be stopped and restarted; finished steps are skipped.
    - The results are in `reports\cv\aggregate_*.json`, and the paper's tables
      are generated from that file.
35. Measure latency on the real camera, with the NIR on:
    ```
    .venv\Scripts\python.exe evaluate.py latency --camera 0 --frames 1800
    ```

---

## Appendix A — What the session contains (`src/data_collection/protocol.py`)

| Block | Time | Purpose |
|---|---|---|
| Calibration | 6 s | Neutral pose; the replay calibrates here, like the live app at start-up |
| Natural driving | 90 s | Natural blinks; false-alarm rate |
| Zone glances | 18 × 9 s | 6 zones × 3, cued and shuffled, each followed by a return to the road |
| Long closures | 5 × 9 s | 3 s closures: an alarm is expected (threshold 1.2 s) |
| Short closures | 5 × 6.7 s | 0.7 s closures: no alarm expected |
| One eye covered | 2 sides × 3 × ~22 s | Hand, phone, hand over one eye: eyes open, then both closed behind the cover, then open |
| Both eyes covered | 7 s | Expected output: eye state unknown |
| Head turns | 2 × 11 s | Over each shoulder and back: baseline drift. Far-eye labels need manual review |
| Sunglasses | 20 s + 3 closures + 6 glances | Eye state unknown; the head channel must keep working |
| Natural driving | 30 s | End of session |

## Appendix B — How the labels are made

- Each eye gets two labels:
  - what the camera can see: open, closed, occluded or sunglasses;
  - what the eye is really doing: open or closed.

  An eye behind a hand is *occluded* to the camera, but *closed* in truth when
  the participant was told to close both eyes. The fusion experiment needs both.
- The start of every segment is never scored: the time until the spoken cue has
  finished, plus a reaction margin of 0.3–5 s.
- In "eyes open" segments, frames where the eye aspect ratio dips like a blink
  are flagged (`blink_suspect`). They are left out of classifier training and
  testing, and kept in the alarm experiments.
- Head-turn eye labels are marked `review`. They are not used until they are
  labelled by hand.
- Labels are only as good as the participant's compliance. That is why step 30
  (the contact sheet) matters.
