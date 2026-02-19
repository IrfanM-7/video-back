import cv2
import numpy as np

def compute_motion_score(video_path):
    cap = cv2.VideoCapture(video_path)

    prev_frame = None
    motion_scores = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_frame is not None:
            diff = cv2.absdiff(prev_frame, gray)
            motion_scores.append(np.mean(diff))

        prev_frame = gray

    cap.release()

    if len(motion_scores) == 0:
        return 0

    return float(np.mean(motion_scores))
