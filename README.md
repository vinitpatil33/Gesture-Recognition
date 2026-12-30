# Webcam gesture recognition

MediaPipe tracks one hand and OpenCV displays its landmarks and gesture label. Try Peace, Devil Horns, Middle Finger, Thumbs Up and Thumbs Down.

## Run on a desktop

Use Python 3.11 or 3.12 with a webcam and a graphical display. From the repository root, run

```sh
python -m pip install -r requirements.txt
python gesture.py
```

Alternatively, run the notebook locally from this folder. Allow camera access, hold one hand facing the camera and press **Esc** in the video window to quit.

The classifier estimates finger curl from three-dimensional landmarks. For thumb signs, curl the other fingers and point your thumb vertically away from the fist. A closed fist should show no label. Occlusion, low light and unusual hand angles can still affect results.

## Check recognition without a webcam

Run `python -m unittest test_gesture`. This downloads public MediaPipe sample photos and checks each pose in both mirror orientations. The thumbs-down case uses a rotated thumbs-up photo.
