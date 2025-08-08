import pytesseract
from PIL import Image
import io
from docx import Document
from typing import Dict, List, Any, Optional
import re
import os
from src.infer import predict_single_document
# Configure Tesseract path for Windows (adjust if needed)
if os.name == 'nt':  # Windows
    possible_paths = [
        r'C:\Program Files\Tesseract-OCR\tesseract.exe',
        r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        r'C:\Tesseract-OCR\tesseract.exe'
    ]

    for path in possible_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            break


def detect_file_type(filename: str) -> str:
    """
    Detect file type based on file extension

    Args:
        filename: Name of the uploaded file

    Returns:
        File type as string ('image' or 'docx')
    """
    ext = filename.lower().split('.')[-1]
    if ext in ['png', 'jpg', 'jpeg', 'tiff', 'bmp']:
        return 'image'
    elif ext == 'docx':
        return 'docx'
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def extract_text_from_image_bytes(file_bytes: bytes) -> Dict[str, Any]:
    """
    Extract text and bounding boxes from uploaded image using OCR

    Args:
        file_bytes: Raw bytes of the image file

    Returns:
        Dictionary containing words, bounding boxes, and full text
    """
    try:
        # Open image from bytes
        image = Image.open(io.BytesIO(file_bytes))

        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Extract full text using OCR
        full_text = pytesseract.image_to_string(image, config='--psm 6')



        # Get detailed OCR data with word positions
        try:
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT, config='--psm 6')

            words = []
            boxes = []

            for i, text in enumerate(data['text']):
                if text.strip() and int(data['conf'][i]) > 30:  # Filter low confidence words
                    words.append(text.strip())
                    # Convert to [x1, y1, x2, y2] format
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    boxes.append([x, y, x + w, y + h])

            # If detailed OCR failed, fall back to simple word extraction
            if not words:
                words = full_text.split()
                boxes = create_dummy_bboxes(words, image.width, image.height)

        except Exception as e:
            print(f"Detailed OCR failed, using simple extraction: {e}")
            words = full_text.split()
            boxes = create_dummy_bboxes(words, image.width, image.height)

        return {
            'words': words,
            'bboxes': boxes,
            'full_text': full_text,
            'image_width': image.width,
            'image_height': image.height
        }

    except Exception as e:
        print(f"OCR Error: {e}")
        return {
            'words': [],
            'bboxes': [],
            'full_text': f"OCR Error: {str(e)}",
            'image_width': 0,
            'image_height': 0
        }


def extract_from_docx_bytes(file_bytes: bytes) -> Dict[str, Any]:
    """
    Extract text from uploaded DOCX file

    Args:
        file_bytes: Raw bytes of the DOCX file

    Returns:
        Dictionary containing words, dummy bounding boxes, and full text
    """
    try:
        file_stream = io.BytesIO(file_bytes)
        doc = Document(file_stream)

        full_text = ""
        words = []

        # Extract from paragraphs
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                full_text += paragraph.text + "\n"
                words.extend(paragraph.text.split())

        # Extract from tables if present
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        full_text += cell.text + " "
                        words.extend(cell.text.split())

        # Create dummy bounding boxes for DOCX
        dummy_boxes = create_dummy_bboxes(words)

        return {
            'words': words,
            'bboxes': dummy_boxes,
            'full_text': full_text,
            'image_width': 1000,
            'image_height': 1000
        }

    except Exception as e:
        print(f"DOCX Error: {e}")
        return {
            'words': [],
            'bboxes': [],
            'full_text': f"DOCX Error: {str(e)}",
            'image_width': 1000,
            'image_height': 1000
        }


def create_dummy_bboxes(words: List[str], page_width: int = 1000, page_height: int = 1000) -> List[List[int]]:
    """
    Create dummy bounding boxes for words (used for DOCX files)

    Args:
        words: List of words
        page_width: Assumed page width
        page_height: Assumed page height

    Returns:
        List of dummy bounding boxes [x1, y1, x2, y2]
    """
    boxes = []
    words_per_line = 10
    word_width = page_width // words_per_line
    line_height = 50

    for i, word in enumerate(words):
        line_num = i // words_per_line
        word_pos = i % words_per_line

        x1 = word_pos * word_width
        y1 = line_num * line_height
        x2 = min(x1 + len(word) * 12, page_width)  # Estimate based on word length
        y2 = min(y1 + line_height, page_height)

        boxes.append([x1, y1, x2, y2])

    return boxes


def extract_metadata_with_patterns(text: str) -> Dict[str, str]:
    """
    Enhanced metadata extraction with better patterns for rental agreements

    Args:
        text: Full text extracted from document

    Returns:
        Dictionary with extracted metadata fields
    """

    # Clean and prepare text for pattern matching
    text_upper = text.upper()
    text_clean = re.sub(r'\s+', ' ', text.strip())

    # Debug: Print text preview to understand structure
    print(f"Text preview for pattern matching: {text_upper[:500]}...")

    # More specific patterns based on common rental agreement formats
    patterns = {
        'agreement_value': [
            # Look for monetary amounts near "rent", "amount", "rupees"
            r'(?:RENT|RENTAL|AMOUNT|SUM|MONTHLY)\s+(?:OF\s+)?(?:RS\.?|RUPEES|₹)?\s*([₹]?[\d,]+(?:\.?\d+)?)',
            r'(?:RS\.?|RUPEES|₹)\s*([₹]?[\d,]+(?:\.?\d+)?)\s*(?:PER MONTH|MONTHLY|RENT)',
            r'([₹][\d,]+(?:\.?\d+)?)\s*(?:ONLY|PER MONTH|MONTHLY)',
            r'CONSIDERATION\s+(?:OF\s+)?(?:RS\.?|RUPEES|₹)?\s*([₹]?[\d,]+(?:\.?\d+)?)',
            r'PAY\s+(?:A\s+)?(?:MONTHLY\s+)?(?:RENT\s+)?(?:OF\s+)?(?:RS\.?|RUPEES|₹)?\s*([₹]?[\d,]+(?:\.?\d+)?)',
            # Match standalone numbers that could be rent amounts
            r'(?:^|\s)([₹]?[\d,]{4,}(?:\.?\d+)?)(?:\s|$)',
        ],
        'party_one': [
            # Look for names after common lessor terms
            r'(?:LESSOR|LANDLORD|OWNER)\s*[:\-]?\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})(?:\s*[,\n]|\s+(?:AND|LESSEE|TENANT))',
            r'(?:MR\.?|MRS\.?|MS\.?|DR\.?)\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})(?:\s*[,\n]|\s+(?:LESSOR|LANDLORD))',
            r'BETWEEN\s+(?:MR\.?|MRS\.?|MS\.?|DR\.?)?\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})(?:\s*[,\n]|\s+AND)',
            # Extract names from address blocks (often lessor info comes first)
            r'(?:^|\n)\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})\s*[,\n]\s*(?:HNO|H\.?NO|HOUSE|D\.?NO)',
        ],
        'party_two': [
            # Look for names after common lessee terms
            r'(?:LESSEE|TENANT|RENTER)\s*[:\-]?\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})(?:\s*[,\n]|\s+(?:AND|LESSOR))',
            r'(?:AND|,)\s+(?:MR\.?|MRS\.?|MS\.?|DR\.?)?\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})(?:\s*[,\n]|\s+(?:LESSEE|TENANT))',
            # Second name in "between X and Y" pattern
            r'BETWEEN\s+[A-Z][A-Za-z\.\s]+\s+AND\s+(?:MR\.?|MRS\.?|MS\.?|DR\.?)?\s*([A-Z][A-Za-z\.\s]+(?:[A-Z][A-Za-z\.\s]*){1,3})',
        ],
        'start_date': [
            # Date patterns near start/commencement terms
            r'(?:FROM|START|COMMENCE|EFFECTIVE|BEGINNING|PERIOD)\s+(?:FROM\s+)?(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
            r'(?:DATED|DATE)\s+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
            r'(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\s+(?:TO|TILL|UNTIL)',
            r'(?:ON\s+)?(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\s+(?:BY|AND)',
            # Look for "1st May 2005" style dates
            r'(\d{1,2}(?:ST|ND|RD|TH)?\s+[A-Z][A-Za-z]+\s+\d{4})',
        ],
        'end_date': [
            # End date patterns
            r'(?:TO|UNTIL|TILL|END|EXPIRE|EXPIRY)\s+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
            r'(?:FROM\s+\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}\s+)(?:TO|TILL|UNTIL)\s+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
            r'(?:TERMINATE|TERMINATION)\s+(?:ON\s+)?(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
        ],
        'renewal_notice': [
            # Notice period patterns
            r'(\d+)\s+DAYS?\s+(?:NOTICE|PRIOR|ADVANCE|WRITTEN)',
            r'(?:NOTICE|PRIOR|ADVANCE)\s+(?:OF\s+)?(\d+)\s+DAYS?',
            r'(?:THIRTY|SIXTY|FIFTEEN|ONE MONTH)\s*\(?(\d+)\)?\s*DAYS?',
            r'(\d+)\s+DAYS?\s+(?:BEFORE|PRIOR TO)',
        ]
    }

    extracted = {}

    for field, pattern_list in patterns.items():
        extracted[field] = ""
        for pattern in pattern_list:
            matches = re.finditer(pattern, text_upper)
            for match in matches:
                value = match.group(1).strip()

                # Field-specific validation and cleaning
                if field in ['party_one', 'party_two']:
                    # Clean party names - remove trailing punctuation and normalize
                    value = re.sub(r'[,\.\:\-\n]+$', '', value.strip())
                    value = ' '.join(value.split())  # Normalize whitespace
                    # Validate it's a reasonable name (not a sentence fragment)
                    if len(value.split()) <= 5 and not any(
                            word in value for word in ['THE', 'PREMISES', 'TERMS', 'CONDITIONS', 'AGREEMENT']):
                        extracted[field] = value
                        break

                elif field == 'agreement_value':
                    # Clean monetary values
                    value = re.sub(r'[₹$₱,]', '', value)
                    value = re.sub(r'[^0-9.]', '', value)
                    # Validate it's a reasonable amount (not too small/large)
                    try:
                        amount = float(value) if value else 0
                        if 1000 <= amount <= 1000000:  # Reasonable rent range
                            extracted[field] = value
                            break
                    except ValueError:
                        continue

                elif field in ['start_date', 'end_date']:
                    # Normalize date format
                    value = re.sub(r'[.]', '/', value)
                    # Handle "1st May 2005" format
                    if any(month in value.upper() for month in
                           ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']):
                        # Convert text date to numeric format if needed
                        pass  # Keep as is for now, can add date parsing later
                    extracted[field] = value
                    break

                elif field == 'renewal_notice':
                    # Validate notice period is reasonable (7-90 days typically)
                    try:
                        days = int(value) if value.isdigit() else 0
                        if 7 <= days <= 90:
                            extracted[field] = value
                            break
                    except ValueError:
                        continue

    return {
        "agreement_value": extracted.get('agreement_value', ''),
        "agreement_start_date": extracted.get('start_date', ''),
        "agreement_end_date": extracted.get('end_date', ''),
        "renewal_notice_days": extracted.get('renewal_notice', ''),
        "party_one": extracted.get('party_one', ''),
        "party_two": extracted.get('party_two', '')
    }


def normalize_bboxes(boxes: List[List[int]], img_width: int, img_height: int) -> List[List[int]]:
    """
    Normalize bounding boxes to 0-1000 scale (required by LayoutLMv3)

    Args:
        boxes: List of bounding boxes [x1, y1, x2, y2]
        img_width: Original image width
        img_height: Original image height

    Returns:
        Normalized bounding boxes
    """
    if img_width == 0 or img_height == 0:
        return boxes

    normalized_boxes = []

    for box in boxes:
        x1, y1, x2, y2 = box

        # Normalize to 0-1000 scale
        norm_x1 = int((x1 / img_width) * 1000)
        norm_y1 = int((y1 / img_height) * 1000)
        norm_x2 = int((x2 / img_width) * 1000)
        norm_y2 = int((y2 / img_height) * 1000)

        # Ensure coordinates are within bounds
        norm_x1 = max(0, min(norm_x1, 1000))
        norm_y1 = max(0, min(norm_y1, 1000))
        norm_x2 = max(0, min(norm_x2, 1000))
        norm_y2 = max(0, min(norm_y2, 1000))

        # Ensure x2 > x1 and y2 > y1
        if norm_x2 <= norm_x1:
            norm_x2 = norm_x1 + 1
        if norm_y2 <= norm_y1:
            norm_y2 = norm_y1 + 1

        normalized_boxes.append([norm_x1, norm_y1, norm_x2, norm_y2])

    return normalized_boxes


def handle_file(file_content: bytes, filename: str) -> Dict[str, Any]:
    """
    Main file processing function using ML model for extraction
    """

    try:
        # Detect file type
        file_type = detect_file_type(filename)

        # Extract text based on file type
        if file_type == 'image':
            extracted_data = extract_text_from_image_bytes(file_content)
        elif file_type == 'docx':
            extracted_data = extract_from_docx_bytes(file_content)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        # Use ML model for metadata extraction (REPLACE REGEX)
        try:
            metadata = predict_single_document(
                extracted_data['words'],
                extracted_data['bboxes']
            )
        except Exception as ml_error:
            print(f"ML model error: {ml_error}")
            # Fallback to empty results if model fails
            metadata = {
                "agreement_value": "",
                "agreement_start_date": "",
                "agreement_end_date": "",
                "renewal_notice_days": "",
                "party_one": "",
                "party_two": ""
            }

        # Return comprehensive results
        word_count = len(extracted_data['words'])
        success_msg = f"Successfully processed {word_count} words from {filename} using ML model"

        return {
            "message": success_msg,
            "filename": filename,
            "size": len(file_content),
            "file_type": file_type,
            "extracted_words_count": word_count,
            "first_10_words": extracted_data['words'][:10] if extracted_data['words'] else [],
            "processing_status": "success",
            "extraction_method": "ml_model",  # Indicate ML usage
            **metadata  # Include ML-extracted metadata
        }

    except Exception as e:
        print(f"Processing Error for {filename}: {e}")
        return {
            "message": f"Error processing {filename}: {str(e)}",
            "filename": filename,
            "size": len(file_content),
            "processing_status": "error",
            "extraction_method": "error",
            "agreement_value": "",
            "agreement_start_date": "",
            "agreement_end_date": "",
            "renewal_notice_days": "",
            "party_one": "",
            "party_two": ""
        }


