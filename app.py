# # app.py
# import streamlit as st
# from ultralytics import YOLO
# import numpy as np
# import cv2
# import tempfile
# import os
# import pandas as pd
# import io

# st.set_page_config(page_title="Retinopathy YOLOv8 Dashboard", layout="centered")
# st.title("Retinopathy detection — YOLOv8")

# # ---------- CONFIG ----------
# MODEL_PATH = "models/best.pt"   # place your exported best.pt here
# DEFAULT_CONF = 0.25
# DEFAULT_IMGSZ = 640
# # ----------------------------

# @st.cache_resource(show_spinner=False)
# def load_model(path):
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Model file not found at {path}. Please put best.pt there.")
#     model = YOLO(path)  # loads your YOLOv8 weights
#     return model

# # load model
# try:
#     model = load_model(MODEL_PATH)
# except Exception as e:
#     st.error(f"Error loading model: {e}")
#     st.stop()

# st.sidebar.header("Inference settings")
# conf = st.sidebar.slider("Confidence threshold", 0.0, 1.0, float(DEFAULT_CONF), 0.01)
# imgsz = st.sidebar.number_input("Image size (pixels)", value=DEFAULT_IMGSZ, step=32)

# st.markdown("Upload a retinal image and get detections (uses your trained model).")
# uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"])

# # Option to test on example image if user wants (optional)
# if st.button("Run sample test image (optional)"):
#     sample_path = "sample_images/example1.jpg"
#     if os.path.exists(sample_path):
#         # Read bytes and create a file-like object with getvalue() to match UploadedFile interface
#         with open(sample_path, "rb") as f:
#             sample_bytes = f.read()
#         uploaded = io.BytesIO(sample_bytes)
#         # io.BytesIO has getvalue(), so the rest of the code can remain unchanged
#     else:
#         st.info("No sample image found in repo. Upload an image instead.")

# if uploaded is not None:
#     # save to temp file
#     tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
#     # uploaded may be a Streamlit UploadedFile or an io.BytesIO
#     try:
#         content = uploaded.getvalue()
#     except Exception:
#         # fallback: if it's a normal file-like object
#         uploaded.seek(0)
#         content = uploaded.read()
#     tfile.write(content)
#     tfile.flush()
#     image_path = tfile.name

#     st.write("Running inference — using same defaults (imgsz and conf) you used in training.")
#     with st.spinner("Running YOLOv8 inference..."):
#         # Run prediction. We set save=False because we'll display results directly.
#         results = model.predict(source=image_path, conf=conf, imgsz=imgsz, save=False)

#     # results is a list (one element for one image)
#     if len(results) == 0:
#         st.warning("No results returned.")
#     else:
#         res = results[0]

#         # Get annotated image (numpy array)
#         try:
#             annotated = res.plot()  # returns numpy array with annotations
#             # ultralytics may return BGR; convert to RGB for streamlit
#             if annotated.shape[2] == 3:
#                 annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
#         except Exception:
#             # fallback: read original image if drawing fails
#             annotated = cv2.imread(image_path)
#             annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

#         # Show annotated image — use_container_width instead of deprecated use_column_width
#         st.image(annotated, caption="Annotated output", use_container_width=True)

#         # Extract detection boxes, classes, confidences
#         boxes = []
#         if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
#             # res.boxes.xyxy, res.boxes.cls, res.boxes.conf
#             xyxy = getattr(res.boxes, "xyxy", None)
#             confs = getattr(res.boxes, "conf", None)
#             cls = getattr(res.boxes, "cls", None)

#             # convert to python lists if tensors
#             try:
#                 xyxy_list = xyxy.cpu().numpy().tolist()
#             except Exception:
#                 try:
#                     xyxy_list = xyxy.tolist()
#                 except Exception:
#                     xyxy_list = []

#             try:
#                 conf_list = confs.cpu().numpy().tolist()
#             except Exception:
#                 try:
#                     conf_list = confs.tolist()
#                 except Exception:
#                     conf_list = []

#             try:
#                 cls_list = cls.cpu().numpy().tolist()
#             except Exception:
#                 try:
#                     cls_list = cls.tolist()
#                 except Exception:
#                     cls_list = []

#             # model.names: mapping id -> label
#             names = model.names if hasattr(model, "names") else {}

#             for i, box in enumerate(xyxy_list):
#                 x1, y1, x2, y2 = [round(float(v), 2) for v in box]
#                 conf_val = round(float(conf_list[i]), 4) if i < len(conf_list) else None
#                 cls_id = int(cls_list[i]) if i < len(cls_list) else None
#                 label = names.get(cls_id, str(cls_id))
#                 boxes.append({
#                     "class_id": cls_id,
#                     "label": label,
#                     "confidence": conf_val,
#                     "x1": x1, "y1": y1, "x2": x2, "y2": y2
#                 })

#         if len(boxes) == 0:
#             st.info("No detections above the selected confidence threshold.")
#         else:
#             df = pd.DataFrame(boxes)
#             st.subheader("Detections")
#             st.dataframe(df)

#     # cleanup temp file
#     try:
#         os.unlink(image_path)
#     except Exception:
#         pass
# else:
#     st.info("Upload an image to start inference.")












# app.py
import streamlit as st
from ultralytics import YOLO
import numpy as np
import cv2
import tempfile
import os
import pandas as pd
import io

st.set_page_config(page_title="Retinopathy YOLOv8 Dashboard", layout="centered")
st.title("Retinopathy detection — YOLOv8")

# ---------- CONFIG ----------
MODEL_PATH = "models/best.pt"   # place your exported best.pt here
DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 640
# ----------------------------

@st.cache_resource(show_spinner=False)
def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at {path}. Please put best.pt there.")
    model = YOLO(path)  # loads your YOLOv8 weights
    return model

# load model
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.sidebar.header("Inference settings")
conf = st.sidebar.slider("Global confidence threshold (used as default)", 0.0, 1.0, float(DEFAULT_CONF), 0.01)
imgsz = st.sidebar.number_input("Image size (pixels)", value=DEFAULT_IMGSZ, step=32)

st.markdown("Upload a retinal image and get detections (uses your trained model).")
uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"])

# Convenient sample test button (will behave like an upload)
if st.button("Run sample test image (optional)"):
    sample_path = "sample_images/example1.jpg"
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            sample_bytes = f.read()
        uploaded = io.BytesIO(sample_bytes)
    else:
        st.info("No sample image found in repo. Upload an image instead.")

# ---------- Helper functions ----------
def iou_xyxy(a, b):
    """IoU for [x1,y1,x2,y2]"""
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    interW = max(0, xB - xA); interH = max(0, yB - yA)
    interArea = interW * interH
    areaA = max(0, (a[2]-a[0])*(a[3]-a[1]))
    areaB = max(0, (b[2]-b[0])*(b[3]-b[1]))
    union = areaA + areaB - interArea
    return interArea / union if union > 0 else 0.0

def encode_image_for_download(img_rgb, fmt=".png"):
    """Return bytes for st.download_button (img_rgb is RGB numpy array)."""
    # convert RGB -> BGR for cv2.imencode
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(fmt, img_bgr)
    if not success:
        return None
    return encoded.tobytes()

# ---------- Inference UI ----------
if uploaded is not None:
    # Save upload to temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    try:
        content = uploaded.getvalue()
    except Exception:
        uploaded.seek(0)
        content = uploaded.read()
    tfile.write(content)
    tfile.flush()
    image_path = tfile.name

    st.write("Running inference — using your trained model (same imgsz/conf defaults).")
    with st.spinner("Running YOLOv8 inference..."):
        results = model.predict(source=image_path, conf=conf, imgsz=imgsz, save=False)

    if len(results) == 0:
        st.warning("No results returned from model.")
    else:
        res = results[0]

        # Post-processing controls
        st.sidebar.subheader("Post-processing options")
        auto_suppress_normal = st.sidebar.checkbox("Suppress 'normal' if overlapping other class", value=True)
        min_area_px = st.sidebar.number_input("Min box area (px)", value=40, step=10)
        iou_suppress_thresh = st.sidebar.slider("IoU to suppress 'normal' with abnormal", 0.1, 0.9, 0.5, 0.05)

        # Per-class thresholds (defaults to global `conf`)
        st.sidebar.subheader("Per-class confidence thresholds")
        class_thresholds = {}
        names = model.names if hasattr(model, "names") else {}
        # Ensure keys are ints
        names = {int(k): v for k, v in names.items()}
        with st.sidebar.expander("Open to set per-class thresholds (defaults = global)"):
            for k, name in names.items():
                val = st.slider(f"{name} threshold", 0.0, 1.0, float(conf), 0.01, key=f"thr_{k}")
                class_thresholds[int(k)] = float(val)

        # Get annotated image (numpy array)
        try:
            annotated = res.plot()  # may return BGR annotated image
            # convert to RGB for streamlit display
            if annotated is not None and annotated.ndim == 3 and annotated.shape[2] == 3:
                annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        except Exception:
            annotated = cv2.imread(image_path)
            annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Extract raw predictions
        raw_preds = []
        if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
            xyxy = getattr(res.boxes, "xyxy", None)
            confs = getattr(res.boxes, "conf", None)
            cls = getattr(res.boxes, "cls", None)
            # convert safely
            try:
                xyxy_list = xyxy.cpu().numpy().tolist()
            except Exception:
                try:
                    xyxy_list = xyxy.tolist()
                except Exception:
                    xyxy_list = []
            try:
                conf_list = confs.cpu().numpy().tolist()
            except Exception:
                try:
                    conf_list = confs.tolist()
                except Exception:
                    conf_list = []
            try:
                cls_list = cls.cpu().numpy().tolist()
            except Exception:
                try:
                    cls_list = cls.tolist()
                except Exception:
                    cls_list = []
            for i, box in enumerate(xyxy_list):
                x1, y1, x2, y2 = [float(v) for v in box]
                area = max(0.0, (x2 - x1) * (y2 - y1))
                conf_val = float(conf_list[i]) if i < len(conf_list) else 0.0
                cls_id = int(cls_list[i]) if i < len(cls_list) else -1
                label = names.get(cls_id, str(cls_id))
                raw_preds.append({
                    "cls_id": cls_id,
                    "label": label,
                    "conf": conf_val,
                    "xyxy": [x1, y1, x2, y2],
                    "area": area
                })

        # Apply per-class and area filters
        filtered = []
        for p in raw_preds:
            thr = class_thresholds.get(p["cls_id"], float(conf))
            if p["conf"] >= thr and p["area"] >= float(min_area_px):
                filtered.append(p)

        # Optionally suppress 'normal' if overlapping non-normal
        if auto_suppress_normal:
            normal_ids = [cid for cid, nm in names.items() if str(nm).lower() == "normal"]
            non_normal = [p for p in filtered if p["cls_id"] not in normal_ids]
            normals = [p for p in filtered if p["cls_id"] in normal_ids]
            keep_normals = []
            for n in normals:
                suppress = False
                for nn in non_normal:
                    if iou_xyxy(n["xyxy"], nn["xyxy"]) >= float(iou_suppress_thresh):
                        suppress = True
                        break
                if not suppress:
                    keep_normals.append(n)
            filtered = non_normal + keep_normals

        # Sort detections by confidence desc
        filtered = sorted(filtered, key=lambda x: x["conf"], reverse=True)

        # Prepare table for display
        boxes = []
        for p in filtered:
            x1, y1, x2, y2 = [round(v, 2) for v in p["xyxy"]]
            boxes.append({
                "class_id": p["cls_id"],
                "label": p["label"],
                "confidence": round(p["conf"], 4),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "area_px": int(round(p["area"]))
            })

        # Overall image label: prefer non-normal if present
        image_label = "unknown"
        image_conf = 0.0
        if len(boxes) > 0:
            non_normal_boxes = [b for b in boxes if str(b["label"]).lower() != "normal"]
            if len(non_normal_boxes) > 0:
                best = max(non_normal_boxes, key=lambda x: x["confidence"])
            else:
                best = max(boxes, key=lambda x: x["confidence"])
            image_label = best["label"]
            image_conf = best["confidence"]

        # Display annotated image + overall label
        st.image(annotated, caption=f"Annotated output — overall: {image_label} ({image_conf:.2f})", use_container_width=True)

        # Download annotated image button
        img_bytes = encode_image_for_download(annotated)
        if img_bytes is not None:
            st.download_button("Download annotated image", data=img_bytes, file_name="annotated.png", mime="image/png")

        # Show detections table
        if len(boxes) == 0:
            st.info("No detections after smart filtering.")
        else:
            df = pd.DataFrame(boxes)
            st.subheader("Detections (filtered)")
            st.dataframe(df)

    # cleanup temp file
    try:
        os.unlink(image_path)
    except Exception:
        pass

else:
    st.info("Upload an image to start inference.")
