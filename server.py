from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import unicodedata
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import cv2
import re

IMG_WIDTH = 600
IMG_HEIGHT = 50

# ---------- Mongolian traditional script unicode ----------
mongolian_re = re.compile(r"[\u1800-\u18AF]")

def mongolian_char_count(text: str) -> int:
    return len(mongolian_re.findall(text))

def confidence_from_pred(pred: np.ndarray) -> float:
    # pred: (1, T, vocab)
    return float(np.mean(np.max(pred[0], axis=-1)))

def sanitize_mongolian(text: str) -> str:
    cleaned = []
    for ch in text:
        cat = unicodedata.category(ch)
        # remove combining marks / format chars
        if cat in ("Mn", "Cf"):
            continue
        if ch in ("\u200b", "\u200c", "\u200d", "\ufeff"):
            continue
        cleaned.append(ch)
    s = "".join(cleaned)
    s = " ".join(s.split())
    return s


# -------------------- CTC Layer --------------------
class CTCLayer(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loss_fn = keras.backend.ctc_batch_cost

    def call(self, y_true, y_pred):
        batch_len = tf.cast(tf.shape(y_true)[0], tf.int64)
        input_len = tf.cast(tf.shape(y_pred)[1], tf.int64) * tf.ones((batch_len, 1), tf.int64)
        label_len = tf.cast(tf.shape(y_true)[1], tf.int64) * tf.ones((batch_len, 1), tf.int64)
        loss = self.loss_fn(y_true, y_pred, input_len, label_len)
        self.add_loss(loss)
        return y_pred


# -------------------- Load model --------------------
model = keras.models.load_model("OCR/hero_model.keras", custom_objects={"CTCLayer": CTCLayer})

prediction_model = keras.Model(
    inputs=model.input[0],
    outputs=model.layers[-2].output,  # softmax output
)

# -------------------- Vocab --------------------
train_csv = pd.read_csv("data/csv/train.csv")
train_labels = [str(w) for w in train_csv["text"].to_numpy()]
unique_chars = sorted(list(set(char for word in train_labels for char in word)))

char_to_num = layers.StringLookup(vocabulary=list(unique_chars), mask_token=None)
num_to_char = layers.StringLookup(vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

# -------------------- Decode --------------------
def decode_prediction(pred: np.ndarray) -> str:
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    decoded = keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    seq = decoded[0]
    seq = tf.boolean_mask(seq, seq != -1)
    text = tf.strings.reduce_join(num_to_char(seq)).numpy().decode("utf-8")
    return text


# -------------------- Rotation helpers --------------------
def rotate_gray_keep_white(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )

# ✅ Alias: чи хаанаас ч rotate_keep_white гэж дуудсан ажиллана
def rotate_keep_white(img: np.ndarray, angle_deg: float) -> np.ndarray:
    return rotate_gray_keep_white(img, angle_deg)


# -------------------- Deskew paper strip (optional but helpful) --------------------
def deskew_and_crop_paper_strip(gray: np.ndarray, pad: int = 25) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, paper = cv2.threshold(blur, 200, 255, cv2.THRESH_BINARY)

    paper = cv2.morphologyEx(
        paper, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (121, 31)),
        iterations=1
    )

    cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return gray

    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)  # ((cx,cy),(w,h), angle)
    angle = rect[-1]

    # OpenCV: angle in [-90,0)
    if angle < -45:
        angle = angle + 90

    gray_r = rotate_gray_keep_white(gray, angle)
    paper_r = rotate_gray_keep_white(paper, angle)

    cnts2, _ = cv2.findContours(paper_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts2:
        return gray_r

    c2 = max(cnts2, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c2)

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(gray_r.shape[1], x + w + pad)
    y2 = min(gray_r.shape[0], y + h + pad)

    return gray_r[y1:y2, x1:x2]

def estimate_baseline_angle_pixels(bin_img: np.ndarray) -> float:
    ys, xs = np.where(bin_img < 128)
    if len(xs) < 200:
        return 0.0

    pts = np.column_stack((xs, ys)).astype(np.float32)

    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)

    vx = float(np.asarray(vx).reshape(-1)[0])
    vy = float(np.asarray(vy).reshape(-1)[0])

    angle = np.degrees(np.arctan2(vy, vx))
    return float(angle)

def deskew_by_baseline(bin_img: np.ndarray) -> np.ndarray:
    ang = estimate_baseline_angle_pixels(bin_img)

    print("baseline angle:", ang)

    if abs(ang) > 8:
        return bin_img

    return rotate_keep_white(bin_img, -ang)

# -------------------- /ocr preprocessing (original) --------------------
def preprocess_bytes_prev(img_bytes: bytes) -> tf.Tensor:
    img = tf.io.decode_image(img_bytes, channels=1, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.transpose(img, perm=[1, 0, 2])  # (W,H,1)
    img = tf.expand_dims(img, axis=0)        # (1,W,H,1)
    return img


# -------------------- Crop height to main text band --------------------
def crop_height_to_text_keep_width(img_white_bg_black_text: np.ndarray, pad: int = 15) -> np.ndarray:
    if img_white_bg_black_text.ndim != 2:
        raise ValueError("Expected grayscale (H,W) image")

    text_mask = (img_white_bg_black_text < 128).astype(np.uint8)
    row_sum = text_mask.sum(axis=1).astype(np.float32)
    if row_sum.max() <= 0:
        return img_white_bg_black_text

    row_sum_s = cv2.blur(row_sum.reshape(-1, 1), (1, 25)).reshape(-1)
    thr = max(2.0, row_sum_s.max() * 0.05)

    rows = np.where(row_sum_s > thr)[0]
    if len(rows) == 0:
        return img_white_bg_black_text

    # largest contiguous segment
    segments = []
    start = rows[0]
    prev = rows[0]
    for r in rows[1:]:
        if r == prev + 1:
            prev = r
        else:
            segments.append((start, prev))
            start = r
            prev = r
    segments.append((start, prev))

    top, bottom = max(segments, key=lambda x: (x[1] - x[0]))
    top = max(0, top - pad)
    bottom = min(img_white_bg_black_text.shape[0] - 1, bottom + pad)

    return img_white_bg_black_text[top:bottom + 1, :]


# -------------------- /camera preprocessing --------------------
def crop_and_binarize_from_bytes(img_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1) deskew + crop the paper strip first (helps a lot)
    crop = deskew_and_crop_paper_strip(gray, pad=25)
    # cv2.imwrite("debug_crop_gray.png", crop)

    # 2) upscale + blur
    crop = cv2.resize(crop, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    crop = cv2.GaussianBlur(crop, (3, 3), 0)

    # 3) blackhat (highlight dark text)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    blackhat = cv2.morphologyEx(crop, cv2.MORPH_BLACKHAT, bh_kernel)
    blackhat = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)

    # 4) threshold
    _, text_mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5) cleanup
    text_mask = cv2.morphologyEx(
        text_mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1
    )
    text_mask = cv2.morphologyEx(
        text_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1
    )
    #cv2.imwrite("debug_text_bin.png", text_mask)

    # 6) white bg + black text
    final = 255 - text_mask
    final = cv2.copyMakeBorder(final, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)

    # 7) baseline deskew, then height crop
    final = deskew_by_baseline(final)
    final = crop_height_to_text_keep_width(final, pad=25)

   # cv2.imwrite("debug_final_for_model.png", final)
    return final


# -------------------- Model input + orientation search --------------------
def binimg_to_model_input(bin_img_0_255: np.ndarray) -> np.ndarray:
    img = cv2.resize(bin_img_0_255, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)     # (H,W,1)
    img = np.transpose(img, (1, 0, 2))     # (W,H,1)
    img = np.expand_dims(img, axis=0)      # (1,W,H,1)
    return img

def rotate_k(img: np.ndarray, k: int) -> np.ndarray:
    return np.rot90(img, k).copy() if k else img

def ocr_best_orientation(bin_crop: np.ndarray) -> dict:
    best = {"text": "", "rotation": 0, "confidence": -1.0, "mongolian_chars": -1, "score": -1.0}

    for k in (0, 1, 2, 3):
        img_k = rotate_k(bin_crop, k)
        x = binimg_to_model_input(img_k)

        pred = prediction_model.predict(x, verbose=0)
        raw_text = decode_prediction(pred)
        text = sanitize_mongolian(raw_text)

        mcount = mongolian_char_count(text)
        conf = confidence_from_pred(pred)
        length = len(text)

        score = (mcount * 10.0) + conf + (length * 0.2)
        if length < 8:
            score -= 50

        if score > best["score"]:
            best = {
                "text": text,
                "rotation": k * 90,
                "confidence": conf,
                "mongolian_chars": mcount,
                "score": score,
            }

    return best


# -------------------- FastAPI --------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    contents = await file.read()
    image = preprocess_bytes_prev(contents)
    pred = prediction_model.predict(image, verbose=0)
    text = sanitize_mongolian(decode_prediction(pred))
    return {"result": text}

@app.post("/camera")
async def camera(file: UploadFile = File(...)):
    contents = await file.read()
    final = crop_and_binarize_from_bytes(contents)
    best = ocr_best_orientation(final)
    return {
        "result": best["text"],
        "rotation": best["rotation"],
        "confidence": best["confidence"],
        "mongolian_chars": best["mongolian_chars"],
    }

# Run:
# uvicorn server:app --reload --host 0.0.0.0 --port 8000