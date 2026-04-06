# Egyptian National ID Extractor

A zero-cost, local, privacy-first application for extracting and decoding information from Egyptian National ID cards using computer vision and OCR.

## Features

- ✅ **Zero Cost** - No subscription or API fees
- ✅ **100% Local** - Runs entirely on your machine
- ✅ **No GPU Required** - Works on CPU
- ✅ **Complete Privacy** - No data sent to external servers
- ✅ **Full MVC Architecture** - Clean, maintainable code structure

## What It Extracts

- First Name & Second Name
- Full Name
- National ID (14-digit)
- Birth Date
- Place of Birth (Governorate)
- Gender
- Address
- Manufacturing ID
- Sequence Number

## Technology Stack

- **Detection**: YOLOv8 object detection
- **OCR**: EasyOCR with Arabic support
- **Image Processing**: OpenCV with advanced preprocessing
- **Web UI**: Streamlit
- **Language**: Python 3.8+

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Egyptian_OCR.git
cd Egyptian_OCR
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Steps to Extract ID Information

1. Upload an image of an Egyptian National ID card
2. The application will:
   - Detect the ID card location
   - Extract all text fields
   - Validate the National ID number
   - Display extracted information

## Project Structure

```
Egyptian_OCR/
├── app.py                          # Main Streamlit application
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
│
├── models/                         # Data models and ML wrappers
│   ├── __init__.py
│   ├── id_card_model.py           # ID card data structures
│   ├── detection_model.py         # YOLO detection wrapper
│   └── ocr_model.py               # EasyOCR wrapper
│
├── controllers/                    # Application logic
│   ├── __init__.py
│   └── id_extraction_controller.py # Main extraction workflow
│
├── weights/                        # Pre-trained YOLO models
│   ├── detect_id_card.pt          # ID card localization
│   ├── detect_id.pt               # ID field detection
│   └── detect_objects.pt          # Additional object detection
│
└── utils/                          # Utility functions
    ├── __init__.py
    ├── id_decoder.py              # ID validation & decoding
    └── image_processing.py        # Image utility functions
```

## ID Card Information Decoded

The application extracts and validates:

### National ID Structure (14 digits)
- **Digit 1**: Century (2=1900s, 3=2000s)
- **Digits 2-3**: Year of birth
- **Digits 4-5**: Month of birth
- **Digits 6-7**: Day of birth
- **Digits 8-9**: Governorate code
- **Digits 10-13**: Sequence number
- **Digit 14**: Check digit (calculated and validated)

### Governorates Supported
- Cairo, Alexandria, Port Said, Suez
- Damietta, Dakahlia, Sharqia, Qalyubia
- Kafr El Sheikh, Gharbia, Monufia, Beheira
- Ismailia, Giza, Beni Suef, Fayoum
- Minya, Asyut, Sohag, Qena
- Aswan, Luxor, Red Sea, New Valley
- Matrouh, North Sinai, South Sinai
- Outside the country

## Key Features Explained

### Image Preprocessing
1. **Denoising** - Removes noise from image
2. **Upscaling** - Increases resolution (4x-200px height min)
3. **CLAHE Enhancement** - Improves contrast
4. **Adaptive Thresholding** - Converts to binary image
5. **Skew Correction** - Auto-rotates tilted images

### ID Validation
- Calculates check digit using weighted algorithm
- Validates birth date format
- Maps governorate codes to names
- Detects gender from ID digit pattern

### OCR Process
1. Detects ID card in image
2. Extracts ID card region
3. Detects individual fields
4. Runs OCR on each field
5. Applies post-processing and validation

## Error Handling

The application gracefully handles:
- Missing or unclear ID cards
- Partially visible IDs
- Low-quality images
- Arabic text extraction errors
- Invalid ID numbers

## Performance

- Average extraction time: 2-5 seconds per image
- Works on CPU (GPU optional for faster processing)
- Memory footprint: ~500MB with models loaded

## Limitations

- Requires clear image of ID card front
- Works best with Arabic text
- Check digit validation may fail on corrupted IDs
- OCR accuracy depends on image quality

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This tool is for legitimate ID extraction and processing purposes only. Users are responsible for ensuring they have proper authorization to extract and process ID information. Respect privacy laws and regulations in your jurisdiction.

## Support

For issues, questions, or suggestions, please open an issue on GitHub.

## Acknowledgments

- YOLOv8 by Ultralytics
- EasyOCR by JaidedAI
- OpenCV community
- Streamlit team
