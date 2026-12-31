Replace the contents of `README.md` with this:

```markdown
# Avada Kedavra Wand Tracker

Renders a live virtual dark wand in your hand and casts **AVADA KEDAVRA!** whenever you flick or slash your wand fast. Uses MediaPipe's pretrained Pose Landmarker to track your shoulders, elbows, and hands, with EMA smoothing and jitter filtering so holding still never triggers false casts.

## Run

Use **Python 3.12**. From this folder:

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python dab_tracking.py

```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dab_tracking.py

```

The app downloads Google's pose model (about 9 MB) into memory each time it starts, so it needs an internet connection and never saves the model to disk.

Stand back so your shoulders and casting arm are clearly in frame. Allow camera access for your terminal if prompted.

## Controls

* **`H`**: switch the wand between **Right**, **Left**, and **Both** hands.
* **`Q`** or **`Esc`**: quit.

## What you see

* **Virtual dark wand**: tracks your active hand's forearm and wrist angle, scaling automatically with your distance from the camera. Only the hand(s) holding the wand can trigger spells—your off-hand is ignored.
* **AVADA KEDAVRA! cast**: flick or slash your wand hand fast enough to cross the speed and travel thresholds. Each cast triggers:
* Jagged emerald-green lightning bolts with forks firing out of the wand tip
* An expanding green shockwave ring, particle burst, and subtle screen flash
* A glowing, tilted **AVADA KEDAVRA!** pop-up that floats upward and fades
* Audio playback of `sounds/avada-kedavra-warning.mp3` (cross-platform via `sounddevice` + `soundfile`)


* **Wand trail & sparks**: a fading green mist trail and sparks follow the wand tip as you move.
* **Live wand-speed meter**: tracks only the active wand hand. The white tick marks the speed needed to cast, and built-in deadzone smoothing keeps the bar flat when you hold still.
* **Cast counter & personal best**: tracks total casts and fastest wand speed in shoulder widths per second.

Speed and travel distance are measured relative to your shoulder width, so stepping closer to or further from the camera keeps detection consistent.

## Options

* `--hand right` / `--hand left` / `--hand both`: choose which hand holds the wand on startup (default: `right`).
* `--half-min-speed 2.4`: minimum sustained wand speed required to cast (default: `1.8` shoulder widths/s). Increase for stricter detection, decrease if flicks aren't registering.
* `--min-speed 3.4`: peak speed threshold for full-power lightning and shockwave scaling (default: `2.6`).
* `--debug`: shows live wand travel distance and speed alongside the detection thresholds.
* `--camera 1`: switch to a different camera index (default: `0`).

To swap the sound effect, replace `sounds/avada-kedavra-warning.mp3` (or update `SOUND_FILE` in `dab_tracking.py` to point to another `.wav` or `.mp3` file).

## Files

* `dab_tracking.py`: pose model download, camera loop, virtual wand and spell VFX rendering, audio playback, and HUD.
* `dabs.py`: shoulder-normalized wrist smoothing, jitter filtering, and wand-flick detection. No camera or model needed.
* `sounds/`: contains `avada-kedavra-warning.mp3`.
* `requirements.txt`: Python dependencies (`mediapipe`, `opencv-contrib-python`, `numpy`, `soundfile`).

```

```