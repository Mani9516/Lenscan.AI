import os, io, tempfile, math
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import threading

_VISUAL_PIPE = None
_AUDIO_PIPE = None
_PIPE_LOCK = threading.Lock()

VISUAL_MODEL = os.getenv("LENSCAN_VISUAL_MODEL", "KoreaPeter/ms-eff-gcvit-b0-celeb-df-v2")
AUDIO_MODEL = os.getenv("LENSCAN_AUDIO_MODEL", "ishiki-labs/ishiki-deepfake-0.5")

def model_status():
    import importlib.util
    return {
        "python": __import__("sys").version.split()[0],
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "transformers_installed": importlib.util.find_spec("transformers") is not None,
        "opencv_installed": importlib.util.find_spec("cv2") is not None,
        "visual_model": VISUAL_MODEL,
        "audio_model": AUDIO_MODEL,
        "device_setting": os.getenv("LENSCAN_DEVICE", "auto"),
    }

def _device():
    try:
        import torch
        if os.getenv("LENSCAN_DEVICE", "auto") == "cpu":
            return -1
        return 0 if torch.cuda.is_available() else -1
    except Exception:
        return -1

def _visual_pipeline():
    # Keep a single model instance in memory; avoids reloading weights for each frame.
    global _VISUAL_PIPE
    if _VISUAL_PIPE is None:
        with _PIPE_LOCK:
            if _VISUAL_PIPE is None:
                from transformers import pipeline
                _VISUAL_PIPE = pipeline("image-classification", model=VISUAL_MODEL,
                                         device=_device(), trust_remote_code=True)
    return _VISUAL_PIPE

def _audio_pipeline():
    global _AUDIO_PIPE
    if _AUDIO_PIPE is None:
        with _PIPE_LOCK:
            if _AUDIO_PIPE is None:
                from transformers import pipeline
                _AUDIO_PIPE = pipeline("audio-classification", model=AUDIO_MODEL,
                                        device=_device(), trust_remote_code=True)
    return _AUDIO_PIPE

def _normalize(preds):
    if isinstance(preds, dict): preds = [preds]
    scores = {}
    for p in preds:
        label = str(p.get("label","")).lower()
        score = float(p.get("score",0))
        if any(x in label for x in ("fake","spoof","synthetic","manipulated")):
            scores["fake"] = max(scores.get("fake",0), score)
        elif any(x in label for x in ("real","bonafide","bona-fide","genuine","authentic")):
            scores["real"] = max(scores.get("real",0), score)
    if "fake" in scores: return scores["fake"]
    if "real" in scores: return 1.0 - scores["real"]
    # Binary classifiers sometimes use LABEL_0 / LABEL_1. Do not guess their meaning.
    raise ValueError("Model returned labels that could not be mapped safely to real/fake. Check the checkpoint's label mapping.")

def _result(score, modality, details, model):
    label = "LIKELY MANIPULATED" if score >= 0.65 else "LIKELY AUTHENTIC" if score <= 0.35 else "INCONCLUSIVE"
    return {"label":label, "fake_score":round(float(score),5), "modality":modality,
            "model":model, "details":details,
            "notice":"Scores are model outputs, not calibrated probabilities or proof."}

def detect_image(data):
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        preds = _visual_pipeline()(image)
        score = _normalize(preds)
        return _result(score,"image",["Single-image visual classification.",
            "The visual model is trained for face-manipulation detection; non-face images may be out of domain."],VISUAL_MODEL)
    except Exception as e:
        return {"error":f"Image analysis could not run: {e}. Confirm model compatibility and check the model card."}

def detect_webcam_frame(data):
    return detect_image(data)

def detect_frame_array(frame_rgb):
    """Fast path for WebRTC callback; returns latest label/score without re-encoding."""
    try:
        image = Image.fromarray(frame_rgb).convert("RGB")
        score = _normalize(_visual_pipeline()(image))
        label = "LIKELY MANIPULATED" if score >= 0.65 else "LIKELY AUTHENTIC" if score <= 0.35 else "INCONCLUSIVE"
        return label, float(score), None
    except Exception as e:
        return "MODEL ERROR", 0.0, str(e)

def detect_video(data, interval=1.5, max_frames=20):
    path = None
    try:
        max_mb = int(os.getenv("LENSCAN_MAX_VIDEO_MB","300"))
        if len(data) > max_mb*1024*1024:
            return {"error":f"Video exceeds the configured {max_mb} MB limit."}
        suffix = ".mp4"
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as f:
            f.write(data); path=f.name
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): return {"error":"Could not open this video. Try MP4/H.264."}
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = total/fps if fps else 0
        step = max(1,int(fps*interval))
        indices = np.linspace(0,max(0,int(total)-1),min(max_frames,max(1,int(duration/max(interval,.1))+1))).astype(int)
        pipe = _visual_pipeline()
        scores=[]
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
            ok, frame = cap.read()
            if not ok: continue
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            scores.append(_normalize(pipe(pil)))
        cap.release()
        if not scores: return {"error":"No readable frames were extracted."}
        # Mean aggregation is transparent; frame-level scores remain available for audit.
        score=float(np.mean(scores))
        result=_result(score,"video",[f"Inspected {len(scores)} sampled frames over approximately {duration:.1f} seconds.",
            f"Frame score range: {min(scores):.3f}–{max(scores):.3f}.",
            "Averaging can hide short manipulated segments; inspect frame-level results for high-stakes use."],VISUAL_MODEL)
        result["frames_analyzed"]=len(scores)
        result["frame_scores"]=[round(float(x),4) for x in scores]
        result["duration_seconds"]=round(float(duration),2)
        return result
    except Exception as e:
        return {"error":f"Video analysis failed: {e}"}
    finally:
        if path and os.path.exists(path): os.remove(path)

def detect_audio(data, filename="audio"):
    path=None
    try:
        # Transformers accepts a path for common audio formats; ffmpeg may be required for mp3/m4a.
        suffix=Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as f:
            f.write(data); path=f.name
        preds=_audio_pipeline()(path)
        score=_normalize(preds)
        return _result(score,"audio",["Audio anti-spoof classification.",
            "Results may vary with language, codec, noise, speaker, and synthesis method."],AUDIO_MODEL)
    except Exception as e:
        return {"error":f"Audio analysis could not run: {e}. Install ffmpeg for compressed audio and verify model support."}
    finally:
        if path and os.path.exists(path): os.remove(path)
