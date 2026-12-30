# Webcam gesture recognition

MediaPipe tracks one hand and OpenCV displays its landmarks and gesture label. Try Peace, Devil Horns, Middle Finger, Thumbs Up and Thumbs Down.

## Run on a desktop

Use Python 3.11 or 3.12 with a webcam and a graphical display. From the repository root, run

```sh
python -m pip install -r requirements.txt
python gesture.py
```

Alternatively, run the notebook locally from this folder. Allow camera access, hold one hand facing the camera and press **Esc** in the video window to quit.

The classifier compares fingertip positions with joints in the mirrored image. Keep the fingers upright for signs like Peace. For thumb signs, curl the other fingers and extend the thumb above the index knuckle or below the wrist. Rotated hands, occlusion and low light can confuse these rules.
