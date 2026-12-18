# Lenscan AI — Multimodal Deepfake Screening

Python + Streamlit application for screening images, video clips / webcam frames, and speech audio for signs of manipulation.

## What is included

- Image screening with a Hugging Face image-classification checkpoint.
- Video screening by sampling frames and aggregating frame scores.
- Continuous webcam frame screening over WebRTC with periodic inference and an on-frame status overlay.
- Audio screening with an audio anti-spoof checkpoint.
- JSON reports, model status panel, upload limits, and a dark forensic-style UI.
- Environment-variable model overrides.

## Quick start

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

The first inference downloads model files from Hugging Face. Allow several GB of free disk space if selecting larger checkpoints. GPU/CUDA is recommended for video throughput; CPU mode is supported but slower.

## Models

Default visual checkpoint: `KoreaPeter/ms-eff-gcvit-b0-celeb-df-v2`  
Default audio checkpoint: `ishiki-labs/ishiki-deepfake-0.5`

The visual checkpoint is a research model described as a frame-level model for images/video. The audio checkpoint is an open-weights speech deepfake / anti-spoof model. The app uses the Transformers pipeline interface with `trust_remote_code=True`; if a checkpoint changes its loading interface or returns unfamiliar class labels, analysis will stop with a visible error rather than silently guessing.

Check each model card and license before redistribution or commercial deployment. The model cards and dependencies can change.

## Datasets for training / evaluation

Do not train and test on randomly split frames from the same source videos; split by source video / identity to reduce leakage.

- FaceForensics++: https://github.com/ondyari/FaceForensics
- Celeb-DF: https://github.com/yuezunli/celeb-deepfakeforensics
- DFDC: https://www.kaggle.com/c/deepfake-detection-challenge
- ASVspoof: https://www.asvspoof.org/

Some datasets require application, terms acceptance, or competition account access. The app does not download gated datasets automatically.

## Important limitations

- This is a screening prototype, not a certified forensic product.
- The displayed score is a model score—not a calibrated probability that content is fake.
- Webcam mode uses WebRTC and screens frames periodically (every 12 callback frames) to balance responsiveness and inference cost. This is near-real-time screening, not a hard real-time guarantee.
- Video scores average sampled frames and can miss short manipulated segments. Increase sampling density for longer / higher-risk reviews.
- The default visual model is face-focused; non-face images, profile faces, occlusions, and unusual domains may be out of distribution.
- Audio screening is speech anti-spoofing, not general sound authenticity analysis.
- Always validate on held-out, cross-dataset media and report precision, recall, F1, ROC-AUC, false-positive rate, and calibration before production claims.

## Production roadmap

1. Build a video-level temporal model and face tracking pipeline.
2. Add WebRTC continuous camera streaming with bounded queues and GPU batching.
3. Add segment-level audio scoring and audio/video synchronization checks.
4. Evaluate on cross-dataset splits, codecs, languages, lighting, and new generators.
5. Add model versioning, signed reports, audit logs, and privacy retention controls.
