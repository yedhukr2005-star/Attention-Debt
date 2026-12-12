# 3-minute demo script

**Setup (before the judges arrive):** app running, camera permission granted,
a fresh baseline calibrated while sitting normally. Have a second browser tab
with a saved session from an earlier test.

## 0:00 - 0:30 · The problem

> "Students and professionals lose concentration without noticing. Blinking
> more or less is not a reliable sign of fatigue - everyone is different. So we
> do not use a fixed threshold. We learn *your* normal, then measure how far you
> drift from it."

## 0:30 - 1:15 · Perception

Start monitoring. Point at the live feed:

> "MediaPipe gives us 478 facial landmarks at 15 fps. From those we compute the
> Eye Aspect Ratio for blinks, PERCLOS for sustained closure, iris position for
> gaze, and head pose with solvePnP."

Blink deliberately, look away, tilt your head - the metrics on the right change
immediately.

## 1:15 - 2:00 · The core novelty

Press **Recalibrate baseline**, keep talking for 60 s:

> "This is the calibration. We store the median and the median absolute
> deviation of every feature - not the mean, because one blink should not
> distort the reference."

Then deliberately drift: slouch, stop blinking, stare, yawn. Watch the gauge:

> "Each indicator becomes a robust z-score against my baseline, saturated and
> weighted. A gate only opens when several indicators deviate together, and a
> 30-second EMA smooths it, so this climbs gradually instead of spiking."

At ~40 after a minute the **10-minute break** card appears. Keep drifting and it
escalates to **20 minutes**.

## 2:00 - 2:40 · Transparency and control

- Point at the explanation line: "Largest deviations: perclos above baseline,
  gaze dispersion above baseline..."
- Move the threshold slider: "The user decides how sensitive the system is."
- Note that blinking *less* also counts as deviation - direction is reported,
  not assumed to be bad.

## 2:40 - 3:00 · History and close

Stop monitoring. Open **Session history**:

> "Every second is saved as numeric features only - no video ever leaves
> memory. You can review the score curve, where breaks were suggested, and
> delete the session."

> "ATTENTION DEBT is a behavioural estimation tool, not a medical device. Its
> novelty is the personal baseline plus sustained multi-indicator drift - and
> every weight is visible and configurable."

## Backup if the live camera fails

Reload and use the **browser camera** expander for a landmark snapshot, then
open a previously saved session to show the score curve and break markers.
