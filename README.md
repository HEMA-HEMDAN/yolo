# AI Vision Playground

A local, CPU-first computer-vision playground built with Python, OpenCV,
Ultralytics YOLO11n, and MediaPipe Gesture Recognizer. It uses one webcam and
one processing loop for all experiments.

## Experiments

| Key | Experiment | What it does |
| --- | --- | --- |
| `1` | YOLO tracking | Detects and tracks objects with the pretrained YOLO11n model. |
| `2` | Hand tracking | Tracks up to two hands, draws the 21-point skeleton, and recognizes gestures. |
| `3` | Air Mouse | Uses the index fingertip to control the desktop cursor and pinches to click. |
| `4` | Virtual objects | Manipulates shaded low-poly 3D objects using single- and two-hand pinches. |
| `5` | Virtual House | Explores a low-poly house with keyboard/mouse controls and hand interactions. |
| `6` | Creative Studio | Opens Air Canvas and Air Piano creative experiences. |
| `Q` | Quit | Closes the webcam and application resources. |
| `Esc` | Leave Virtual House | Returns to YOLO from mode 5; in other modes it quits. |

Air Mouse starts **INACTIVE**. In experiment 3, press `Space` to enable or
disable cursor control. An open pinch between thumb and index finger left-clicks;
thumb and middle finger right-click. A closed fist pauses movement, and losing
the hand pauses movement and releases any tracked buttons. The right hand is
preferred when both hands are visible.

To prefer the left hand, change `preferred_hand` in `AIR_MOUSE_CONFIG` in
[`index.py`](./index.py).

### Virtual object controls

- Pinch thumb and index finger to grab an object under the pinch point.
- Move the pinched hand to drag; rotate your palm to rotate the object.
- Pinch with both hands to translate, scale, and rotate the selected object.
- Release the pinch to throw with hand velocity.
- Open palm gestures push nearby objects. A closed fist destroys a nearby object.
- Press `Space` to pause/resume interaction.
- Press `N` to add a primitive, `M` for a sphere, `B` for a pyramid, and `T`
  for a torus.
- Press `Tab` to cycle selection, `R` to reset the selected object, `C` to reset
  the scene, and `Delete` to remove the selected object.
- Press `[` / `]` to switch powers and `E` to activate the selected power.
- Press `F` to switch game modes and `X` to reset the active challenge.
- Press `H` to show/hide the help line.

The 3D sandbox includes gravity, ground and object collisions, bounce, friction,
throw momentum, fixed-step physics, particle bursts, shockwaves, freeze,
explosion, magnet, and slow-motion powers. Free Play, Target Smash, Catch
Objects, and Chaos Survival are available in the existing Mode 4 screen.

The objects are rendered as 3D meshes with perspective, shading, and depth-aware
selection over the webcam image. Hand position controls an approximate virtual
interaction plane; this is **not** room-aware augmented reality or physical
depth tracking.

### Virtual House controls

Mode `5` opens a separate Panda3D window. The webcam remains active only for
MediaPipe processing; its image is never shown in the house.

- `W`, `A`, `S`, `D`: move; mouse: look; `Shift`: sprint; `Space`: jump.
- Mouse capture is active by default. `Escape` pauses and releases the cursor;
  `Enter` resumes and recaptures it. `I` toggles inverted Y; `-`/`=` adjust
  mouse sensitivity.
- `E`: interact/grab/throw; `Tab`: show the house guide.
- `C`: toggle ceilings; `1`-`5`: switch experiment; paused `Backspace` returns
  to the mode selector.
  `Q`: quit.
- Point to highlight a nearby object and pinch to grab/move/drop it. Throwing
  uses recent mapped hand motion.
- Pinch doors to open/close them and pinch the marked switches to toggle room
  lights or the television. The kitchen drawer also opens/closes on pinch.
- Three procedural creatures provide lightweight gameplay: Buddy follows,
  Runner escapes, and the Troublemaker wanders mischievously. A held fist plus
  forward hand movement triggers a punch; repeated hits have a cooldown.
- Five stars, a score, and five optional missions are included. The centralized
  audio manager generates lightweight WAV effects and ambient tones, with
  configurable volume categories and mute support.

The hand interaction volume uses a smoothed, camera-relative plane and a
clamped depth heuristic. It is not calibrated metric depth. Virtual House
shares the application's webcam and MediaPipe recognizer, with a latest-frame
worker so inference does not block Panda3D's update loop.

### Creative Studio

Mode `6` opens Creative Studio. Press `C` for Air Canvas or `P` for Air Piano.
Both experiences reuse the same webcam capture and MediaPipe recognizer.
The mirrored webcam feed is used as the background behind the Canvas/Piano
interface. Press `0` to show or hide the camera background.

- Air Canvas: pinch to draw, release pinch to stop, open palm to pause drawing,
  fist to temporarily erase, and `[` / `]` to resize the brush.
- Air Canvas keyboard controls include `B` brush, `C` color, `E` eraser,
  `U` undo, `Y` redo, `X` clear, `S` save PNG, `G` grid, `H` symmetry,
  and `V` classic/effects mode.
  `M` toggles an optional mirrored drawing coordinate mode.
- Air Piano: fingertips enter visible keys, with simultaneous finger and
  two-hand note support. `A W S E D F T G Y H U J K O L` provides keyboard
  testing. `[` / `]` change octave, `S` sustain, `R` recording, `P` playback,
  and `X` clears the recording.

Piano audio uses the native FluidSynth library and the system
`/usr/share/sounds/sf2/TimGM6mb.sf2` SoundFont when available. TimGM6mb
availability is hardware/environment dependent; missing FluidSynth, audio
output, or the SoundFont leaves an explicit unavailable status rather than
pretending to provide piano audio.

## Requirements

- Ubuntu desktop with an X11 session for Air Mouse. Wayland does not permit the
  global cursor input used by this experiment.
- Python 3.12 (the version used to validate this project).
- Panda3D 1.10.16 for the Virtual House renderer.
- A webcam available as camera index `0`.
- The model files in this repository:
  - `yolo11n.pt`
  - `models/gesture_recognizer.task`

The pretrained models are included; the application does not train or download
models at runtime.

## Setup

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the CPU-only PyTorch build first:

```bash
python -m pip install torch==2.15.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
```

Then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

OpenCV distributions share the `cv2` module. MediaPipe declares
`opencv-contrib-python` while Ultralytics uses `opencv-python`; the project was
validated with the pinned OpenCV version in `requirements.txt`. If you already
have a working OpenCV installation, avoid installing a second OpenCV wheel into
that environment.

## Run

From the project directory:

```bash
python index.py
```

The webcam opens at 640×480. Air Mouse uses the X11 XTEST extension and the
current desktop dimensions. It does not run on Wayland; no `sudo` workaround is
used. Cursor movement is disabled until you explicitly press `Space` in
experiment 3.

## Tests

Run the automated tests with:

```bash
python -m unittest -v test_hand_tracking test_air_mouse
```

Air Mouse tests use a mocked mouse controller and do not move or click the
desktop. Renderer and interaction tests use synthetic meshes and landmarks and
do not require webcam access. Run the full project suite with:

```bash
python -m unittest -v
```

## Model and dependency notes

The checked-in model files are third-party pretrained assets. Review their
upstream terms before redistributing this repository. Runtime dependencies are
pinned in [`requirements.txt`](./requirements.txt); PyTorch is installed
separately so the CPU-only build can be selected explicitly.
