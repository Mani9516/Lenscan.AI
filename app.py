import streamlit as st
from src.detectors import (
    detect_image, detect_video, detect_audio, model_status,
    detect_webcam_frame
)
from src.reporting import make_report
from PIL import Image
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av, threading
import tempfile, os, time

class LiveDeepfakeProcessor:
    def __init__(self):
        self.counter = 0
        self.latest_label = "WAITING FOR FRAMES"
        self.latest_score = 0.0
        self.latest_error = None
        self.lock = threading.Lock()

    def recv(self, frame):
        from src.detectors import detect_frame_array
        image = frame.to_ndarray(format="rgb24")
        self.counter += 1
        # Analyze periodically to keep the stream responsive on consumer hardware.
        if self.counter % 12 == 0:
            label, score, error = detect_frame_array(image)
            with self.lock:
                self.latest_label, self.latest_score, self.latest_error = label, score, error
        with self.lock:
            label, score, error = self.latest_label, self.latest_score, self.latest_error
        display = image.copy()
        text = f"{label}  |  score {score:.0%}" if not error else "MODEL ERROR — see details below"
        cv2 = __import__("cv2")
        cv2.rectangle(display, (12, 12), (min(display.shape[1]-12, 540), 58), (8, 18, 31), -1)
        cv2.putText(display, text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (99, 230, 219), 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(display, format="rgb24")

st.set_page_config(page_title="Lenscan AI | Deepfake Intelligence", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#e9eef8; --muted:#8e9bb2; --panel:#111a2b; --line:#26344c; --cyan:#63e6db; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 75% 0%, #172d46 0%, #0a1020 48%, #080d18 100%); color:var(--ink); }
[data-testid="stSidebar"] { background:#0c1423; border-right:1px solid #26344c; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#f2f6ff !important; }
p, label, .stMarkdown { color:#d4deed; }
.hero { padding:24px 28px; border:1px solid #2a3c55; border-radius:20px;
background:linear-gradient(115deg,rgba(21,43,65,.95),rgba(14,24,41,.92)); margin-bottom:18px; }
.eyebrow { color:#63e6db; letter-spacing:2px; font-size:11px; font-weight:700; }
.hero h1 { font-size:34px; margin:8px 0 4px; }
.hero p { color:#aab8cc; margin:0; }
.metric { background:rgba(17,26,43,.88); border:1px solid #263850; border-radius:14px; padding:16px; }
.metric .k { color:#91a2ba; font-size:12px; }
.metric .v { font:600 24px 'Space Grotesk'; color:#f3f7ff; margin-top:5px; }
.panel { background:rgba(17,26,43,.82); border:1px solid #263850; padding:18px; border-radius:16px; }
.smallmuted { color:#8e9bb2; font-size:12px; }
div.stButton > button { background:#63e6db; color:#07141e; border:0; border-radius:10px; font-weight:700; min-height:42px; }
div.stButton > button:hover { background:#8af4eb; color:#07141e; }
.stTabs [data-baseweb="tab"] { color:#aebbd0; }
.stTabs [aria-selected="true"] { color:#63e6db !important; }
div[data-testid="stFileUploader"] { background:#101a2a; border:1px dashed #3b536f; border-radius:14px; padding:12px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ◈ LENSCAN **AI**")
    st.caption("MULTIMODAL MEDIA FORENSICS")
    page = st.radio("WORKSPACE", ["Overview", "Image analysis", "Video analysis", "Live camera", "Audio analysis", "Model & data"])
    st.divider()
    st.markdown("**SYSTEM STATUS**")
    status = model_status()
    st.markdown(f"<span style='color:#63e6db'>●</span> App online", unsafe_allow_html=True)
    st.caption("Models load on first analysis. Internet is required for first-time model downloads.")
    st.divider()
    st.caption("Research support tool · Not a legal determination")

def hero(title, sub):
    st.markdown(f'<div class="hero"><div class="eyebrow">MEDIA AUTHENTICITY WORKSPACE</div><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)

def show_result(result):
    if result.get("error"):
        st.error(result["error"])
        return
    label = result.get("label", "INCONCLUSIVE")
    score = float(result.get("fake_score", 0))
    color = "#ff7474" if label == "LIKELY MANIPULATED" else "#63e6db" if label == "LIKELY AUTHENTIC" else "#f4c76b"
    st.markdown(f"""<div class="panel">
      <div class="smallmuted">MODEL ASSESSMENT</div>
      <h2 style="color:{color}!important;margin:6px 0">{label}</h2>
      <div style="font-size:28px;font-weight:700;color:#f3f7ff">{score:.1%} <span class="smallmuted">estimated manipulation score</span></div>
      <div class="smallmuted">This is a model score, not a calibrated probability of truth.</div>
    </div>""", unsafe_allow_html=True)
    st.progress(min(max(score,0),1))
    st.write("**Analysis details**")
    for item in result.get("details", []):
        st.write("• " + item)
    with st.expander("Technical metadata"):
        st.json({k:v for k,v in result.items() if k not in ("details", "error")})
    report = make_report(result)
    st.download_button("Download analysis report (JSON)", report, file_name="lenscan_report.json", mime="application/json")

if page == "Overview":
    hero("See beyond the frame.", "A unified workspace to inspect images, video streams and speech for signs of synthetic or manipulated media.")
    c1,c2,c3 = st.columns(3)
    for col, title, desc, tag in [
        (c1,"IMAGE FORENSICS","Inspect facial regions and frame-level visual artifacts.","Image"),
        (c2,"VIDEO INTELLIGENCE","Sample frames across a clip and aggregate model scores.","Video / live"),
        (c3,"AUDIO AUTHENTICITY","Screen speech audio for spoofing patterns.","Audio")]:
        with col:
            st.markdown(f'<div class="metric"><div class="eyebrow">{tag.upper()}</div><div class="v">{title}</div><p class="smallmuted">{desc}</p></div>',unsafe_allow_html=True)
    st.write("")
    a,b,c = st.columns(3)
    for col, val, label in [(a,"3","Media modalities"),(b,"Frame-level","Video inspection"),(c,"Local-first","Inference path")]:
        with col: st.markdown(f'<div class="metric"><div class="v">{val}</div><div class="k">{label}</div></div>',unsafe_allow_html=True)
    st.info("Start with Image analysis, Video analysis or Audio analysis in the left navigation. Models are downloaded only when first needed.")
    st.markdown("**Important:** deepfake detectors can fail on new generators, low-resolution media, heavy compression, edits, and out-of-domain samples. Use results as forensic indicators—not proof.")

elif page == "Image analysis":
    hero("Image analysis", "Upload a still image for visual manipulation screening.")
    up = st.file_uploader("Choose an image", type=["jpg","jpeg","png","webp"])
    if up:
        col1,col2 = st.columns([1,1])
        with col1: st.image(up, caption=up.name, use_container_width=True)
        with col2:
            st.markdown('<div class="panel"><b>Ready for inspection</b><p class="smallmuted">The image is processed locally after model weights are available.</p></div>',unsafe_allow_html=True)
            if st.button("Analyze image", use_container_width=True):
                with st.spinner("Loading model and inspecting image..."):
                    result = detect_image(up.getvalue())
                show_result(result)

elif page == "Video analysis":
    hero("Video analysis", "Sample a clip at configurable intervals and combine frame-level evidence.")
    up = st.file_uploader("Choose a video", type=["mp4","mov","avi","mkv"])
    interval = st.slider("Frame sampling interval (seconds)", 0.5, 5.0, 1.5, 0.5)
    max_frames = st.slider("Maximum frames to inspect", 4, 48, 20, 4)
    if up and st.button("Analyze video", use_container_width=True):
        with st.spinner("Extracting frames and running visual model..."):
            result = detect_video(up.getvalue(), interval, max_frames)
        show_result(result)

elif page == "Live camera":
    hero("Live camera screening", "Run periodic frame checks from your webcam. For continuous low-latency streaming, deploy with a GPU and tune the sampling rate.")
    st.warning("Camera access is provided by your browser. Keep the preview running only while you have permission to analyze the recording.")
    camera = st.camera_input("Capture a frame for screening")
    if camera and st.button("Analyze captured frame"):
        with st.spinner("Inspecting frame..."):
            result = detect_webcam_frame(camera.getvalue())
        show_result(result)
    st.caption("This starter implements on-demand webcam frame screening. Continuous real-time streaming is an extension point; it requires a persistent WebRTC session and adequate inference hardware.")

elif page == "Audio analysis":
    hero("Audio analysis", "Screen uploaded speech for synthetic or spoofed audio characteristics.")
    up = st.file_uploader("Choose audio", type=["wav","mp3","flac","ogg","m4a"])
    if up:
        st.audio(up)
        if st.button("Analyze audio", use_container_width=True):
            with st.spinner("Loading audio model and analyzing..."):
                result = detect_audio(up.getvalue(), up.name)
            show_result(result)

elif page == "Model & data":
    hero("Models, datasets & runtime", "Configure the model checkpoints and understand the evaluation boundaries.")
    st.markdown("### Configured model checkpoints")
    st.code("""Visual: KoreaPeter/ms-eff-gcvit-b0-celeb-df-v2
Audio:  ishiki-labs/ishiki-deepfake-0.5
Runtime: PyTorch + Transformers + timm + OpenCV""")
    st.markdown("### Dataset references")
    st.markdown("""
- **FaceForensics++** — real videos and manipulated versions generated using Deepfakes, Face2Face, FaceSwap and NeuralTextures. Access requires accepting dataset terms.
- **Celeb-DF-v2** — challenging celebrity deepfake video benchmark; use its official access process.
- **ASVspoof** — speech anti-spoofing benchmark series for bona-fide and spoofed speech.
- **DFDC** — large-scale deepfake detection dataset hosted through Kaggle / research access.
""")
    st.markdown("### Runtime checks")
    st.json(status)
    st.warning("The selected checkpoints are research models. Verify their model cards, licenses, preprocessing assumptions and performance on your target domain before production use. No accuracy figure is claimed by this application.")
    st.markdown("### Environment variables")
    st.code("""LENSCAN_VISUAL_MODEL=KoreaPeter/ms-eff-gcvit-b0-celeb-df-v2
LENSCAN_AUDIO_MODEL=ishiki-labs/ishiki-deepfake-0.5
LENSCAN_DEVICE=auto
LENSCAN_MAX_VIDEO_MB=300""")
