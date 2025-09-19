# src/parsing.py
from __future__ import annotations
import hashlib, re, shutil, os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF

# ---- OCR stack (optional; we degrade gracefully) ----
OCR_AVAILABLE = False
OCR_REASON = "unknown"
TES_CMD = None
TES_VER = None
PIL_VER = None

try:
    import pytesseract
    from PIL import Image, ImageOps, ImageFilter
    PIL_VER = getattr(Image, "__version__", "unknown")
    # Resolve tesseract binary: env var first, then common paths.
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        "/opt/homebrew/bin/tesseract",           # macOS (Apple Silicon Homebrew)
        "/usr/local/bin/tesseract",              # macOS (Intel Homebrew)
        "/usr/bin/tesseract",                    # Linux
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",  # Windows
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for c in [c for c in candidates if c]:
        if Path(str(c)).exists() or shutil.which(str(c)):
            pytesseract.pytesseract.tesseract_cmd = str(c)
            TES_CMD = str(c)
            break
    try:
        TES_VER = str(pytesseract.get_tesseract_version())
        OCR_AVAILABLE = True
        OCR_REASON = "ok"
    except Exception as e:
        OCR_AVAILABLE = False
        OCR_REASON = f"tesseract not callable: {e}"
except Exception as e:
    OCR_AVAILABLE = False
    OCR_REASON = f"pytesseract/Pillow import failed: {e}"
    Image = None  # type: ignore

@dataclass
class ParseResult:
    doc_id: str
    text: str

def get_ocr_status() -> Dict[str,str]:
    return {
        "ocr_available": str(OCR_AVAILABLE),
        "tesseract_cmd": TES_CMD or "",
        "tesseract_version": TES_VER or "",
        "pillow_version": PIL_VER or "",
        "why_not": "" if OCR_AVAILABLE else OCR_REASON,
    }

def _stable_doc_id(file_path: str) -> str:
    p = Path(file_path)
    try:
        h = hashlib.md5(p.read_bytes()).hexdigest()[:8]
    except Exception:
        h = "00000000"
    return f"{p.stem}-{h}"

# ---- Lightweight helpers you already import ----
def detect_year(text: str) -> str:
    if not isinstance(text, str) or not text.strip(): return ""
    years = re.findall(r"(19[5-9]\d|20[0-3]\d)", text)
    return max(years) if years else ""

_COUNTRY_TOKENS = [
    "Afghanistan","Albania","Algeria","Angola","Argentina","Armenia","Australia","Austria","Azerbaijan",
    "Bangladesh","Belarus","Belgium","Benin","Bhutan","Bolivia","Bosnia","Botswana","Brazil","Bulgaria","Burkina Faso","Burundi",
    "Cambodia","Cameroon","Canada","Central African Republic","Chad","Chile","China","Colombia","Comoros","Congo","Costa Rica","Cote d'Ivoire","Ivory Coast","Croatia","Cuba","Cyprus","Czech",
    "Denmark","Djibouti","Dominican","Dominica","Ecuador","Egypt","El Salvador","Eritrea","Estonia","Eswatini","Ethiopia",
    "Fiji","Finland","France","Gabon","Gambia","Georgia","Germany","Ghana","Greece","Guatemala","Guinea","Guinea-Bissau","Guyana",
    "Haiti","Honduras","Hungary","Iceland","India","Indonesia","Iran","Iraq","Ireland","Israel","Italy",
    "Jamaica","Japan","Jordan","Kazakhstan","Kenya","Kiribati","Kuwait","Kyrgyzstan","Laos","Latvia","Lebanon","Lesotho","Liberia",
    "Libya","Lithuania","Luxembourg","Madagascar","Malawi","Malaysia","Maldives","Mali","Malta","Mauritania","Mauritius",
    "Mexico","Moldova","Mongolia","Montenegro","Morocco","Mozambique","Myanmar","Namibia","Nepal","Netherlands","New Zealand",
    "Nicaragua","Niger","Nigeria","North Macedonia","Norway","Oman","Pakistan","Panama","Papua New Guinea","Paraguay","Peru",
    "Philippines","Poland","Portugal","Qatar","Romania","Russia","Rwanda","Samoa","Saudi Arabia","Senegal","Serbia",
    "Sierra Leone","Singapore","Slovakia","Slovenia","Solomon Islands","Somalia","South Africa","South Sudan","Spain",
    "Sri Lanka","Sudan","Suriname","Sweden","Switzerland","Syria","Tajikistan","Tanzania","Thailand","Timor-Leste","Togo",
    "Tonga","Tunisia","Turkey","Turkiye","Turkmenistan","Tuvalu","Uganda","Ukraine","United Arab Emirates","UAE",
    "United Kingdom","UK","England","Scotland","Wales","United States","USA","Uruguay","Uzbekistan","Vanuatu","Venezuela",
    "Viet Nam","Vietnam","Yemen","Zambia","Zimbabwe","Global","Headquarters","HQ"
]
def simple_country_guess(text: str) -> str:
    if not isinstance(text, str) or not text.strip(): return ""
    low = text.lower()
    for c in _COUNTRY_TOKENS:
        if c.lower() in low:
            return "Global/HQ" if c in {"Global","Headquarters","HQ"} else c
    return ""

# ---- OCR helpers ----
def _pil_from_pixmap(pix) -> "Image.Image":
    # Convert PyMuPDF pixmap to PIL Image
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

def _preprocess_for_ocr(img: "Image.Image") -> "Image.Image":
    g = ImageOps.grayscale(img)
    g = g.filter(ImageFilter.SHARPEN)
    return g.point(lambda x: 0 if x < 160 else 255)

def _ocr_page(page, dpi: int = 300, lang: str = "eng") -> str:
    if not OCR_AVAILABLE:
        return ""
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    pil = _preprocess_for_ocr(_pil_from_pixmap(pix))
    try:
        return pytesseract.image_to_string(pil, lang=lang, config="--oem 3 --psm 6")
    except Exception:
        try:
            return pytesseract.image_to_string(pil, lang=lang, config="--oem 3 --psm 11")
        except Exception:
            return ""

def _needs_ocr(collected_text: str, pages: int) -> bool:
    if not isinstance(collected_text, str): return True
    chars = len(collected_text.strip())
    if chars == 0: return True
    return pages > 0 and (chars / max(1, pages)) < 120  # low text density

# ---- Main API ----
def parse_file(file_path: str, ocr_lang: str = "eng") -> ParseResult:
    p = Path(file_path)
    doc_id = _stable_doc_id(file_path)

    try:
        doc = fitz.open(file_path)
    except Exception:
        return ParseResult(doc_id=doc_id, text="")

    # Pass 1: native text
    native_chunks: List[str] = []
    for page in doc:
        try:
            native_chunks.append(page.get_text("text"))
        except Exception:
            native_chunks.append("")
    native_text = "\n".join(native_chunks).strip()

    # Pass 2: OCR if needed
    if _needs_ocr(native_text, pages=len(doc)):
        if OCR_AVAILABLE and TES_CMD:
            ocr_chunks: List[str] = []
            for page in doc:
                ocr_chunks.append(_ocr_page(page, dpi=300, lang=ocr_lang))
            ocr_text = "\n".join(ocr_chunks).strip()
            final = ocr_text if len(ocr_text) > len(native_text) else native_text
            return ParseResult(doc_id=doc_id, text=final)
        else:
            return ParseResult(doc_id=doc_id, text=native_text)

    return ParseResult(doc_id=doc_id, text=native_text)
