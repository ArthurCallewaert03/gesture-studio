# Gesture Studio

A local webcam dashboard powered by the Hugging Face model [dima806/hand_gestures_image_detection](https://huggingface.co/dima806/hand_gestures_image_detection). Includes live classification, image upload, top-five scores, confidence filtering, inference timing, gesture-change history, and CSV export.

## Run on Windows

Use Python 3.11 or newer. From this folder in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8000, click **Load model**, then **Enable camera**. Allow the browser to access your webcam. You can also upload a JPEG, PNG, or WebP under 5 MB and 16 megapixels.

The first model load downloads about 350 MB of weights and caches them in the Hugging Face cache. Internet access is needed for that download. Later runs reuse the cached model. Frames go to the Python server on your computer for inference. CUDA is used automatically when supported by your PyTorch installation. CPU inference also works, with speed depending on your hardware.

## Model behavior

The model classifies the entire frame into one of 18 gestures. Show one hand clearly, close to the camera with a simple background. It provides a single classification for each frame. Hand landmarks and separate predictions for two hands would require an additional hand detector. The model has no background/no-hand class and can assign high confidence to an empty scene. Confidence filtering is a display threshold and does not establish that a hand is present.

Supported labels are read directly from the model configuration. Examples include palm, fist, peace, like, dislike, call, and ok. The camera preview can be mirrored independently of the image sent to the model. The dashboard processes one request at a time and captures a fresh frame after each response, keeping a backlog from accumulating. The interval control adds a delay between requests.

The timeline records confident gesture changes and retains the most recent 100 events in browser memory. Export before refreshing to save them. Inference time measures preprocessing and model execution on the server. It excludes network transfer and the interval delay.

## Configuration

To use another compatible Transformers image-classification model with safetensors weights, set `GESTURE_MODEL` before starting the server.

```powershell
$env:GESTURE_MODEL = 'dima806/hand_gestures_image_detection'
python app.py
```

The server binds to localhost on port 8000. Camera access works on localhost. A deployment on another machine requires HTTPS for browser camera permissions. Google Fonts supplies optional dashboard fonts with local fallback fonts available.

The interaction is inspired by the [MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer). Predictions here use the Hugging Face image classifier. See the linked model card for its training details and Apache 2.0 license.
