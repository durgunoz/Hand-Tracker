# HandMusic

Control music with your hands using vision-based hand tracking!

## Prerequisites

- Python 3.8+
- Webcam

## Installation

Install the required dependencies:

```bash
pip install opencv-python mediapipe pygame
```

## How to Run

Run the main tracker script:

```bash
python test_hand_tracker.py
```

## Controls

The application uses hand landmarks to detect "pinches" (touching your thumb tip to a finger tip).

- **Right Hand**:
  - **Index Pinch**: Toggles the **Kick** sound (looped while held).
  - **Middle Pinch**: Toggles the **Drum** sound (looped while held).
- **Left Hand**:
  - **Index Pinch**: Toggles the **Loop** track (looped while held).

Press **'q'** in the camera window to quit.

## Troubleshooting

- **Camera not found**: Ensure no other application is using your webcam.
- **Sounds not loading**: Verify that the files `kick1.wav`, `drum1.wav`, and `loop1.wav` exist in the `assets/` directory.
- **MediaPipe Error**: Ensure `assets/hand_landmarker.task` is present (it is required by the vision engine).
