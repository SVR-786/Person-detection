# Person Detection

A web application that detects people in uploaded videos using YOLO
and returns a new video with bounding boxes and confidence scores.

## Architecture

| Part     | Technology                                   | Hosting                      |
|----------|----------------------------------------------|------------------------------|
| Frontend | Next.js, React, TypeScript, Tailwind CSS     | Vercel                       |
| Backend  | Python, FastAPI, Ultralytics YOLO, OpenCV    | Local (cloud host later)     |

## Project structure

    Person-detection/
    ├── frontend/   # Next.js web app (upload, preview, download)
    ├── backend/    # FastAPI + YOLO video processing
    ├── .gitignore
    └── README.md

## Status

Work in progress. Setup instructions will be added as each milestone is completed.