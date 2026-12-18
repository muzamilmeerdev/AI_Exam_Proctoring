# AI Exam Proctoring System

A local desktop application that displays webcam face tracking and estimates
head orientation. It is an observation aid: looking in a particular direction
does **not** prove cheating, and alerts are only potential review events.

## Requirements

- Python 3.10-3.12 (the pinned MediaPipe release provides wheels for these versions)
- A webcam and permission for desktop applications to access it
- Tkinter (included with most standard Python installations)

## Install

Open a terminal in this folder and install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

On Windows, if Tkinter is unavailable, install or repair Python with the
**Tcl/Tk and IDLE** optional feature enabled.

## Run

```powershell
python main.py
```

The camera calibrates the face position and head pose from its first 30 frames;
keep your face steady briefly while the HUD shows calibration progress. It then
tracks head turns and face shifts in the camera frame. The default head-turn
thresholds are 10 degrees yaw and 8 degrees pitch; a movement is recorded after
it remains stable for 0.4 seconds. Face shifts are detected at about 8% of the
face-box width or height and the position baseline recenters after a captured
shift. Threshold changes can be applied live while the camera is running. Use
the `Sound: ON/OFF` control to mute or restore tones and spoken announcements.
The camera and MediaPipe processing run on a background thread. Stop the
camera or close the window to end the session.

The first camera start downloads the local MediaPipe object-detection model.
Internet is needed for that one-time download. Speech alerts use the installed
Windows voice and run offline.

## Privacy and interpretation

- Frames are processed locally and are not uploaded.
- The application does not record video.
- Direction alerts play an asynchronous warning sound; repeated movement
  events escalate to a different critical sound. A notification sounds once
  when the face is lost and will not repeat until the face returns.
- Face and hand tracking use stricter confidence thresholds; gadget scans run
  more frequently with a higher object-confidence cutoff. Good lighting and a
  clear camera view still matter, and detections can be wrong.
- Stable direction changes, including looking straight, and common gadgets held
  near a detected hand are announced with speech. Each direction is spoken once
  with an alert sound at the same stable change, including straight. Supported
  COCO gadget labels include phone, laptop, mouse, keyboard, and remote.
- The live feed and movement snapshots show only the face outline; eye and lip
  contours are not drawn.
- Alerts use custom synthesized alarm sounds with a different cue per event.
  Their perceived loudness depends on the computer's Windows sound level and
  connected speakers.
- Movement and gadget snapshots have a side panel showing the alert name and
  detected direction, and are saved in the local `captures/` folder.
- Movement history remains in memory only until the application is closed.
- Head direction is not evidence of intent or misconduct. Consider context,
  accessibility needs, camera placement, and technical limitations before any
  review.

## Project files

- `main.py` - application entry point
- `dashboard.py` - Tkinter dark dashboard and controls
- `camera.py` - background webcam capture and session state
- `face_detector.py` - MediaPipe face detection and face-outline tracking
- `gadget_detector.py` - local gadget and hand detection
- `head_pose.py` - OpenCV head-pose estimation and direction thresholds
- `alert_system.py` - in-memory event history and cooldown
- `sound_alerts.py` - asynchronous Windows sound alerts
- `snapshot_store.py` - local still-image storage for direction alerts
- `tests/` - focused unit tests
