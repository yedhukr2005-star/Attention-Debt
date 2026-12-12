# Full presentation script (5 minutes)

Slide-by-slide, word-for-word, with the live demo folded in. Times are targets.

---

## Slide 1 · Title (0:00 - 0:20)

> "Hi, we're building **ATTENTION DEBT** - a personalised cognitive overload
> detection system. It uses your laptop webcam to notice when your
> concentration is fading, and it suggests a break *before* you burn out.
> It's a behavioural estimation tool for students and professionals, not a
> medical device."

Show: project name, one-line tagline, team.

---

## Slide 2 · The problem (0:20 - 0:50)

> "Everyone here has studied for three hours and only noticed afterwards
> how tired they were. The problem is that fatigue is gradual: you don't
> feel yourself getting slower.
>
> The obvious fix is a webcam that watches your eyes. But most attempts
> use fixed rules - 'if you blink more than twenty times a minute you're
> tired'. That fails, because **everyone is different**. Some people blink
> rarely when focused. Some move their head a lot naturally. Glasses,
> resting heart rate, posture - all different."

---

## Slide 3 · Our idea (0:50 - 1:20)

> "So we don't compare you to an average person. We compare you to
> **yourself**, earlier, when you were fresh.
>
> The system:
> 1. watches your face with MediaPipe - 478 landmarks,
> 2. learns *your* normal behaviour in a 60-second calibration,
> 3. then scores how far you drift from it, second by second,
> 4. and only asks for a break when **several indicators** deviate
>    **together** and **sustained** - not on one bad moment."

Show: the pipeline diagram.

---

## Slide 4 · What we measure (1:20 - 1:50)

> "From the landmarks we compute five families of behavioural signals:
>
> - **Eye Aspect Ratio** - how open your eyes are - for blink detection,
> - **PERCLOS** - the percentage of time your eyes are closed - the
>   best-established fatigue proxy in this set,
> - **gaze spread** from the iris position,
> - **head pose** - yaw, pitch, roll - via solvePnP,
> - and **mouth aspect ratio** for yawn candidates.
>
> All of them are ratios, so they don't depend on how close you sit to
> the camera."

---

## Slide 5 · The score (1:50 - 2:30)

> "Here's the core. For each feature we compute a robust z-score against
> your baseline - median and median absolute deviation, not mean and
> standard deviation, so one blink can't distort the reference.
>
> We take the **absolute** magnitude, because blinking *less* than normal
> is just as much a deviation as blinking more. We saturate it, weight the
> features, and multiply by a **gate** that grows with how many indicators
> deviate together. Finally we smooth it with a 30-second exponential
> average.
>
> The result is one number, 0 to 100 - the **Personal Cognitive Drift
> Score** - with a transparent breakdown of which features moved and
> whether they went above or below your baseline."

Show: formula + weights table.

---

## Slide 6 · Breaks (2:30 - 2:45)

> "When the smoothed score stays above your threshold for a full minute,
> we suggest a **10-minute break**. If it keeps climbing past threshold
> plus 25, we suggest **20 minutes**. After you acknowledge, it stays
> quiet for five minutes unless things get worse. The threshold is a
> slider - you decide how sensitive it is."

---

## Live demo (2:45 - 4:00)

**Before the talk:** app running, camera permission granted, baseline
already calibrated, and one saved session from earlier in a history tab.

> "Let me show it. This is my face, live - landmarks on, blink rate,
> PERCLOS, gaze spread and head motion updating."
> *(blink, look away, tilt head)*
>
> "Now watch the drift score. I'll deliberately stop blinking, slouch and
> stare." *(60-90 s)*
>
> "It climbed gradually - that's the smoothing - and the explanation
> tells you *why*: PERCLOS above baseline, gaze spread above baseline...
> And there's the 10-minute break card."
>
> "Every second is saved as numbers only - no video - so I can review the
> session afterwards." *(open Session history)*

**Backup if the camera fails:** use the browser camera expander for a
landmark snapshot, then open the saved session and narrate the score curve.

---

## Slide 7 · Why this is different (4:00 - 4:30)

> "Three things make this more than a blink counter:
>
> 1. **Personal baseline** - no fixed threshold, so it adapts to you.
> 2. **Sustained, multi-indicator logic** - gated and smoothed, so it
>    doesn't cry wolf.
> 3. **Transparency** - every weight and threshold is in one config file,
>    and the score always explains itself. Nothing is a black box."

---

## Slide 8 · Tech + limitations (4:30 - 4:50)

> "It's Python 3.11 with OpenCV, MediaPipe, NumPy and Pandas, a Streamlit
> dashboard with Plotly charts, fully local, with 49 automated tests.
>
> To be honest about limits: it's a behavioural proxy, not clinically
> validated; lighting, glasses and head angle affect accuracy; and a
> baseline recorded while tired makes deviations look smaller."

---

## Slide 9 · Close (4:50 - 5:00)

> "ATTENTION DEBT: it doesn't measure fatigue against the average person -
> it measures it against **you on a good day**. Thank you."

---

## Q&A prep

**"Is this medical?"**
> "No - it's an experimental behavioural estimate, explicitly not a
> diagnostic tool, and the UI says so."

**"Why not use a trained fatigue model?"**
> "A deep model needs labelled fatigue data, which is scarce and
> subjective. Our baseline approach needs zero training data, runs in
> real time on a laptop, and is explainable - which matters for a
> prototype you can trust."

**"What if you blink a lot naturally?"**
> "That's exactly what the baseline absorbs - your normal rate becomes
> the reference, and only change counts."

**"Can it be fooled?"**
> "Yes - looking calm while tired, or moving your head for no reason,
> both add noise. The multi-indicator gate and smoothing reduce it, but
> we don't claim perfection."

**"Privacy?"**
> "All local, video never stored, only numeric features are saved, and
> sessions can be deleted from the dashboard."
