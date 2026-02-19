from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
import shutil
import os
import subprocess
import imageio_ffmpeg
import json
from datetime import datetime

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create outputs folder if not exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Serve outputs folder
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    input_path = f"temp_{file.filename}"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"outputs/highlight_{timestamp}.mp4"

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(input_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    window_seconds = 10
    window_frames = fps * window_seconds

    motion_scores = []
    prev_gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            motion_scores.append(np.mean(diff))
        else:
            motion_scores.append(0)

        prev_gray = gray

    cap.release()

    if len(motion_scores) < window_frames:
        return {"error": "Video too short"}

    segments = []

    for _ in range(3):
        max_score = 0
        best_start = 0

        for i in range(0, len(motion_scores) - window_frames):
            window_score = np.mean(motion_scores[i:i+window_frames])
            if window_score > max_score:
                max_score = window_score
                best_start = i

        segments.append(best_start)
        motion_scores[best_start:best_start+window_frames] = [0]*window_frames

    clip_files = []

    for idx, start_frame in enumerate(segments):
        start_time = start_frame / fps
        clip_name = f"clip_{idx}.mp4"

        subprocess.run([
            ffmpeg_path,
            "-y",
            "-ss", str(start_time),
            "-t", str(window_seconds),
            "-i", input_path,
            "-c", "copy",
            clip_name
        ])

        clip_files.append(clip_name)

    with open("merge_list.txt", "w") as f:
        for clip in clip_files:
            f.write(f"file '{clip}'\n")

    subprocess.run([
        ffmpeg_path,
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", "merge_list.txt",
        "-c", "copy",
        output_path
    ])

    for clip in clip_files:
        os.remove(clip)

    os.remove("merge_list.txt")
    os.remove(input_path)

    # Save history
    history_entry = {
        "filename": output_path,
        "created_at": timestamp
    }

    history_file = "history.json"

    if os.path.exists(history_file):
        with open(history_file, "r") as f:
            history_data = json.load(f)
    else:
        history_data = []

    history_data.append(history_entry)

    with open(history_file, "w") as f:
        json.dump(history_data, f)

    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename="highlight.mp4"
    )


@app.get("/history")
def get_history():
    if os.path.exists("history.json"):
        with open("history.json", "r") as f:
            return json.load(f)
    return []
