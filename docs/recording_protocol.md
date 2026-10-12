# Recording protocol for the ASOC experiments

This is the data collection behind every result in the paper except latency.
One ~13-minute session per participant gives the labels for all five
experiments, because each instruction (look at the mirror, close your eyes,
cover your left eye) fixes the ground truth for that stretch of video.

| Experiment | Uses these parts of the session | Ground truth |
|---|---|---|
| E1 Eye-state classifier | all segments, crops of both eyes | instructed visible class per eye |
| E2 Conformal coverage, ACI | same crops, in time order | same |
| E3 Eye-pair fusion | one eye covered (open, then closed under the hand); both covered; sunglasses | instructed open/closed state of the hidden eye |
| E4 Cockpit zones | 6 zones × 3 cued glances, plus road | instructed zone |
| E5 Alarms | 5 long (3 s) and 5 short (0.7 s) closures, closures under one covered eye, distraction glances, head turns | instructed events |

## 1. Before the first participant

- **Ethics approval.** The sessions record video of faces, which is personal
  data under the GDPR. Get approval from the faculty's ethics committee before
  recruiting, and check whether they require a data protection impact assessment.
- **Consent form.** It should cover:
  - what is recorded, and that it is face video;
  - where it is stored and for how long;
  - that the participant is identified only by a code (S01, S02, ...);
  - the right to withdraw;
  - **separately:** whether derived eye crops may be published with the paper.
    Applied Soft Computing asks for a data availability statement. If
    participants don't agree to publication, the statement will be "available on
    request" for the derived data only.
- **Storage.** Videos stay under `data/`, which git ignores. Keep that folder on
  an encrypted disk. Never put names in subject codes, file names or `--notes`.
- **Participants.** Aim for 12–15. A paired Wilcoxon test cannot reach p < 0.05
  with fewer than 6, and cross-validation uses one fold per 2–3 people.
  Vary:
  - sex and age;
  - skin tone and eye shape;
  - glasses: about a third should wear their own clear glasses.
- **Sunglasses.** Use one pair of dark sunglasses for everyone and note the model.

## 2. Setup

**Parked car (preferred).** The mirrors, speedometer, centre screen and lap are
real, so the zone experiment measures the real geometry. Engine off, parking
brake on.

**Lab mock-up.** Put a marker at each zone. Measure the marker angles from the
driver's eye point in a real car of the type you are modelling. Do **not** use
the zone centres from `spherical_gaze.py`: they are what the experiment tests,
so placing the markers there would make the test circular. Note the setup in
`--setup`.

**Camera.**
- Use the same mount for everyone: steering column or dashboard, facing the
  driver, 60–80 cm from the face.
- The Basler is used when `USE_BASLER_CAMERA=1` is set in `.env`; otherwise
  OpenCV opens `--camera`.
- Check that the face fills a reasonable part of the frame and that both eyes
  are sharp.

**Screen and sound.** The recorder speaks every cue. A high tone means "do it
now"; a low tone means "back to the road". The laptop screen can sit anywhere
the experimenter can see it. In a mock-up it can sit at the road position.

## 3. Each session

1. **Dry run, once, without a participant:**
   ```powershell
   .venv\Scripts\python.exe src\data_collection\record_session.py --subject S00 --quick --consent-confirmed --setup "dry run"
   ```
   It takes about 5 minutes. Check:
   - the spoken cues are audible;
   - the preview shows the face;
   - the fps in the status line holds at the camera rate.
2. **Explain to the participant:**
   - they will hear instructions;
   - high tone = do it now, low tone = come back to the road;
   - they should behave naturally: look at the mirrors the way they would
     while driving;
   - for "close your eyes", close them until the low tone.
3. **Record:**
   ```powershell
   .venv\Scripts\python.exe src\data_collection\record_session.py --subject S01 --consent-confirmed `
       --glasses none --lighting "car, daylight" --setup "parked car, camera on steering column, 70 cm"
   ```
   - The recorder pauses twice: before sunglasses go on, and after they come
     off. Hand them over and press **SPACE**.
   - **Q** twice aborts; everything recorded so far is kept.
   - The zone order is shuffled per participant from a recorded seed.
4. **Extract**, roughly one to two minutes of processing per minute of video:
   ```powershell
   .venv\Scripts\python.exe src\data_collection\extract_session.py data\sessions\S01\session_1
   ```
   It prints how many frames had a face. If a face was found in much less than
   95% of the non-pause frames, check the camera position before the next
   participant.
5. **Optional second session** (`--session 2`) under different lighting, for
   example at night with IR only. This is the distribution-shift test for ACI.

## 4. What the session contains (`src/data_collection/protocol.py`)

| Block | Time | Purpose |
|---|---|---|
| Calibration | 6 s | Neutral pose; the replay calibrates here, like the live app at start-up |
| Natural driving | 90 s | Natural blinks; false-alarm rate |
| Zone glances | 18 × 9 s | 6 zones × 3, cued and shuffled, each followed by a return to the road |
| Long closures | 5 × 9 s | 3 s closures: an alarm is expected (threshold 1.2 s) |
| Short closures | 5 × 6.7 s | 0.7 s closures: no alarm expected |
| One eye covered | 2 sides × 3 × ~22 s | Hand over one eye: eyes open, then both closed under the hand, then open |
| Both eyes covered | 7 s | Expected output: eye state unknown |
| Head turns | 2 × 11 s | Over each shoulder and back: baseline drift; far-eye labels need review |
| Sunglasses | 20 s + 3 closures + 6 glances | Eye state unknown; the head channel must keep working |
| Natural driving | 30 s | End of session |

Labels come from the instructions, so they are only as good as the
participant's compliance:
- The first part of each segment (the cue plus reaction time) is never scored.
- Frames inside "eyes open" segments where the EAR dips like a blink are flagged
  (`blink_suspect`). They are left out of classifier training and testing by
  default.
- Head-turn eye labels are marked `review` and are not used until they are
  labelled by hand.

## 5. Analysis

Once all sessions are extracted:

```powershell
.venv\Scripts\python.exe run_cv.py --folds 5 --seeds 0 1 2
```

The script does the following:
1. builds subject-level folds, so every participant is tested exactly once;
2. trains the classifier for each fold and seed;
3. calibrates the temperature on the fold's `cal` subjects and the conformal
   threshold on its `conf_cal` subjects;
4. replays the test participants' sessions through every method variant:
   - proposed;
   - fusion without the conformal rule;
   - drop the hidden eye;
   - average both eyes;
   - EAR threshold;
   - angle thresholds;
   - no baseline adaptation;
5. pools everything into `reports/cv/aggregate_*.json`: one value per
   participant, mean ± std, Wilcoxon tests against the proposed method,
   Friedman tests and seed variability.

The paper's result tables are generated from that file.

Latency is measured separately, on the recording hardware:
```powershell
.venv\Scripts\python.exe evaluate.py latency --camera 0 --frames 1800
```
