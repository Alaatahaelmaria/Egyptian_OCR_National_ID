"""
Egyptian National ID Extractor - Full MVC Application
Zero Cost | No Internet | No GPU | 100% Local | Complete Privacy
"""

import streamlit as st
import cv2
from PIL import Image
import numpy as np
from ultralytics import YOLO
import pandas as pd
from datetime import datetime
import io
import easyocr
import re
from dataclasses import dataclass, asdict
from typing import Optional, Dict, List, Tuple

# ============================================================================

@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int
    class_name: str
    confidence: float = 0.0
    def crop_from_image(self, image: np.ndarray) -> np.ndarray:
        return image[self.y1:self.y2, self.x1:self.x2]

@dataclass
class IDCardData:
    first_name: str = ""
    second_name: str = ""
    full_name: str = ""
    national_id: str = ""
    national_id_original: str = ""
    was_corrected: bool = False
    manufacturing_id: str = ""
    birth_date: str = ""
    place_of_birth: str = ""
    governorate_code: str = ""
    gender: str = ""
    sequence: str = ""
    address: str = ""
    def to_dict(self) -> Dict:
        return {k:v for k,v in asdict(self).items() if v}
    def is_valid(self) -> bool:
        return bool(self.national_id or self.first_name)

@dataclass
class DetectionResult:
    success: bool
    data: IDCardData
    error: Optional[str] = None
    original_image: Optional[np.ndarray] = None
    annotated_image: Optional[np.ndarray] = None
    preprocessed_images: Dict[str, np.ndarray] = None

# ============================================================================

class IDDecoder:
    GOVERNORATE_MAP = {
        '01': "Cairo", '02': "Alexandria", '03': "Port Said", '04': "Suez",
        '11': "Damietta", '12': "Dakahlia", '13': "Sharqia", '14': "Qalyubia",
        '15': "Kafr El Sheikh", '16': "Gharbia", '17': 'Monufia', '18': "Beheira",
        '19': "Ismailia", '21': "Giza", '22': "Beni Suef", '23': "Fayoum",
        '24': "Minya", '25': "Asyut", '26': "Sohag", '27': "Qena",
        '28': "Aswan", '29': "Luxor", '31': "Red Sea", '32': "New Valley",
        '33': "Matrouh", '34': "North Sinai", '35': "South Sinai",
        '88': "Outside the country"
    }

    @staticmethod
    def calculate_check_digit(id_13: str) -> Optional[int]:
        if len(id_13) != 13 or not id_13.isdigit():
            return None
        weights = [2,7,6,5,4,3,2,7,6,5,4,3,2]
        total = sum(int(d)*w for d,w in zip(id_13, weights))
        return (11 - total%11)%10

    @staticmethod
    def validate_and_correct(national_id: str) -> Tuple[Optional[str], bool, str, Optional[str]]:
        clean_id = re.sub(r'\D','',national_id)
        if len(clean_id)<13: return None,False,clean_id,"Too short"
        id_13=clean_id[:13]
        expected = IDDecoder.calculate_check_digit(id_13)
        if expected is None: return None,False,clean_id,"Invalid format"
        was_corrected=False
        if len(clean_id)>=14:
            if int(clean_id[13]) != expected: was_corrected=True
        corrected = id_13+str(expected)
        return corrected, was_corrected, clean_id, None

    @staticmethod
    def decode(national_id: str) -> Dict[str,str]:
        if not national_id or len(national_id)!=14: return {}
        try:
            century = national_id[0]
            year,month,day = national_id[1:3],national_id[3:5],national_id[5:7]
            gov,seq = national_id[7:9],national_id[9:13]
            gender_digit=int(national_id[12])
            if not (1<=int(month)<=12 and 1<=int(day)<=31): return {}
            birth_year=('20' if century=='3' else '19')+year
            return {'birth_date':f"{day}-{month}-{birth_year}",
                    'place_of_birth':IDDecoder.GOVERNORATE_MAP.get(gov,"Unknown"),
                    'governorate_code':gov,
                    'gender':"Male" if gender_digit%2==1 else "Female",
                    'sequence':seq}
        except: return {}

# ============================================================================

class ImageProcessor:
    @staticmethod
    def preprocess_advanced(img: np.ndarray) -> Optional[np.ndarray]:
        if img is None: return None
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img.copy()
        denoised = cv2.fastNlMeansDenoising(gray,h=10)
        h,w=denoised.shape
        scale = max(4.0,200/h)
        upscaled=cv2.resize(denoised,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8))
        enhanced=clahe.apply(upscaled)
        binary = cv2.adaptiveThreshold(enhanced,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,11,2)
        return ImageProcessor.correct_skew(binary)

    @staticmethod
    def correct_skew(image: np.ndarray) -> np.ndarray:
        coords = np.column_stack(np.where(image>0))
        if len(coords)==0: return image
        angle = cv2.minAreaRect(coords)[-1]
        if angle<-45: angle=-(90+angle)
        else: angle=-angle
        (h,w)=image.shape[:2]
        M=cv2.getRotationMatrix2D((w//2,h//2),angle,1.0)
        return cv2.warpAffine(image,M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def draw_bounding_boxes(image: np.ndarray, bboxes: List[BoundingBox]) -> np.ndarray:
        img=image.copy()
        colors={'national_id':(0,255,0),'firstname':(255,0,0),'secondname':(0,0,255),
                'fullname':(255,255,0),'address':(255,0,255),'manfucturing_id':(0,255,255)}
        for b in bboxes:
            color = colors.get(b.class_name,(128,128,128))
            cv2.rectangle(img,(b.x1,b.y1),(b.x2,b.y2),color,3)
            text=f"{b.class_name}: {b.confidence:.2f}"
            (tw,th),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
            cv2.rectangle(img,(b.x1,b.y1-th-10),(b.x1+tw,b.y1),color,-1)
            cv2.putText(img,text,(b.x1,b.y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
        return img

# ============================================================================

class OCREngine:
    def __init__(self, reader):
        self.reader = reader
    @staticmethod
    def arabic_to_english(text:str)->str:
        return text.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789'))

# ============================================================================

class IDExtractionController:
    def __init__(self, model_path: Optional[str]=None, confidence: float=0.25):
        self.confidence=confidence
        self.model=self._load_yolo_model(model_path)
        self.reader=self._load_ocr_reader()
        self.ocr_engine=OCREngine(self.reader)

    @staticmethod
    def _load_yolo_model(model_path: Optional[str]) -> YOLO:
        weight_files=["detect_id.pt","detect_id_card.pt","detect_odjects.pt"]
        if model_path: return YOLO(model_path)
        for wf in weight_files:
            try: return YOLO(wf)
            except FileNotFoundError: continue
        raise FileNotFoundError("No YOLO weight file found. Ensure one of 'detect_id.pt','detect_id_card.pt','detect_odjects.pt' exists.")

    @staticmethod
    @st.cache_resource
    def _load_ocr_reader():
        return easyocr.Reader(['ar','en'],gpu=False)

# ============================================================================

def main():
    st.set_page_config(page_title="Egyptian ID Extractor",page_icon="🆔",layout="wide")
    st.title("🆔 Egyptian ID Information Extractor")
    st.markdown("### Zero Cost | No Internet | No GPU | 100% Local | Complete Privacy")

    with st.sidebar:
        st.header("⚙️ Settings")
        try:
            controller = IDExtractionController()
            st.success("✅ System Ready")
        except Exception as e:
            st.error(f"❌ {e}")
            st.stop()
        confidence = st.slider("Confidence Threshold",0.1,0.9,0.25,0.05)
        controller.confidence=confidence
        show_boxes=st.checkbox("Show Bounding Boxes",True)
        show_preproc=st.checkbox("Show Preprocessing",False)
        input_mode=st.radio("Input Method:",["Upload Image","Use Camera"])

    img_pil=None
    if input_mode=="Upload Image":
        uploaded = st.file_uploader("📤 Upload Egyptian ID",type=['jpg','jpeg','png'])
        if uploaded: img_pil=Image.open(uploaded)
    else:
        cam_img=st.camera_input("📸 Take photo")
        if cam_img: img_pil=Image.open(cam_img)

    if img_pil:
        st.subheader("📷 Original")
        st.image(img_pil,width='stretch')
        if st.button("🚀 Extract Information"):
            img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            st.info("Processing...")
            # TODO: integrate full processing pipeline here
            st.warning("⚠️ Pipeline integration placeholder. Add detection, OCR, and Mod-11 extraction here.")

if __name__=="__main__":
    main()
