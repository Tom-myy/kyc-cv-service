# KYC Verification Service

Python service for KYC face verification and passport OCR.

It provides a FastAPI endpoint that:
- validates liveness from 3 face frames + landmarks,
- compares the user face against the passport face,
- extracts MRZ-based passport data (including date of birth),
- forwards the final verification payload to a Java backend.

## Features

- Liveness checks from 3 frames (`movement`, `parallax`, `direction`).
- Passport-vs-user face matching with 3 decision bands:
  - `approve` (automatic pass),
  - `manual_review`,
  - `reject`.
- MRZ OCR pipeline with:
  - `pytesseract` backend (preferred),
  - `easyocr` fallback.
- Unified verification payload builder for Java integration.
- Debug image dumps for troubleshooting OCR and input frames.

## Tech Stack

- Python 3.10+
- FastAPI + Uvicorn
- OpenCV, NumPy, Pillow
- `face_recognition`
- `pytesseract`, `easyocr`

Dependencies are listed in `requirements.txt`.

## Project Structure

- `main.py` - FastAPI app and `/api/verify-face` endpoint.
- `services/liveness_service.py` - liveness scoring and checks.
- `services/passport_service.py` - passport image checks and face matching.
- `services/passport_ocr.py` - MRZ detection, OCR, TD3 parsing.
- `services/verification_result.py` - final payload schema builder.
- `utils/image_utils.py` - image decoding helpers.
- `tests/` - unit tests for decisioning, MRZ parsing, and payload shape.
- `application.properties` - Java backend host config.

## Setup

1. Create and activate a virtual environment.
2. Install Python dependencies.
3. (Recommended) Install Tesseract OCR binary on your OS.

```powershell
cd "C:\MyMainFolder\Its_me\Programing\diploma\kyc-verification-service"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Tesseract Note

The service auto-detects common Windows Tesseract paths. If Tesseract is not installed, OCR falls back to `easyocr`.

## Configuration

`application.properties` is used to configure where results are forwarded:

```properties
java.backend.host=127.0.0.1
```

At runtime the service sends verification results to:

- `http://<java.backend.host>:8080/api/internal/kyc/passport-data`

## Run the Service

```powershell
cd "C:\MyMainFolder\Its_me\Programing\diploma\kyc-verification-service"
.\.venv\Scripts\Activate.ps1
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API docs will be available at:
- `http://127.0.0.1:8000/docs`

## API

### `POST /api/verify-face`

Multipart form-data fields:
- `photo1`, `photo2`, `photo3` - user face images.
- `lmk1`, `lmk2`, `lmk3` - JSON strings with landmarks:
  - `nose`, `leftEye`, `rightEye` (each with `x`, `y`).
- `passport_photo` - passport image.

Optional header:
- `Authorization: Bearer <token>` (forwarded to Java backend).

Possible top-level response statuses:
- `passed`
- `manual_review`
- `failed`

## Example Request (PowerShell)

```powershell
$uri = "http://127.0.0.1:8000/api/verify-face"
$lmk1 = '{"nose":{"x":120,"y":150},"leftEye":{"x":95,"y":130},"rightEye":{"x":145,"y":130}}'
$lmk2 = '{"nose":{"x":100,"y":150},"leftEye":{"x":75,"y":130},"rightEye":{"x":125,"y":130}}'
$lmk3 = '{"nose":{"x":140,"y":150},"leftEye":{"x":115,"y":130},"rightEye":{"x":165,"y":130}}'

Invoke-RestMethod -Uri $uri -Method Post -Headers @{ Authorization = "Bearer <token>" } -Form @{
  photo1 = Get-Item ".\frame1.jpg"
  photo2 = Get-Item ".\frame2.jpg"
  photo3 = Get-Item ".\frame3.jpg"
  passport_photo = Get-Item ".\passport.jpg"
  lmk1 = $lmk1
  lmk2 = $lmk2
  lmk3 = $lmk3
}
```

## Run Tests

```powershell
cd "C:\MyMainFolder\Its_me\Programing\diploma\kyc-verification-service"
python -m unittest discover -s tests -p "test_*.py"
```

## Debug Artifacts

During runs, the service may save debug images such as:
- `debug_face_*.jpg`
- `debug_passport_*.jpg`
- `debug_frames/debug_mrz_*.jpg`

These files help inspect OCR preprocessing and MRZ crop quality.

## Notes and Limitations

- `face_recognition` requires native dependencies (can be heavy to install).
- OCR quality strongly depends on passport image quality and MRZ visibility.
- CORS is currently open to all origins (`*`) in `main.py`.

## License

No license file is currently included in this repository.

