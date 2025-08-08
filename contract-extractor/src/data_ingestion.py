# src/data_ingestion.py
import pandas as pd
import pathlib as pl
from typing import Dict, List, Any
import pytesseract
from PIL import Image
from docx import Document
import io


def load_training_labels(csv_path: str = "data/train.csv") -> pd.DataFrame:
    """Load and clean training labels"""
    df = pd.read_csv(csv_path)

    # Debug: Print actual column names
    print(f"Actual CSV columns: {list(df.columns)}")

    # Clean column names (remove spaces, lowercase, replace spaces with underscores)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    print(f"Cleaned columns: {list(df.columns)}")

    return df


def process_training_files() -> List[Dict[str, Any]]:
    """Process all training files with automatic file extension detection"""
    train_labels = load_training_labels()
    training_samples = []

    # Print debug information
    print(f"CSV columns found: {list(train_labels.columns)}")
    if len(train_labels) > 0:
        print(f"Sample row: {dict(train_labels.iloc[0])}")

    # Auto-detect filename column
    filename_column = None
    for col in train_labels.columns:
        if 'file' in col.lower():
            filename_column = col
            break

    if filename_column is None:
        filename_column = train_labels.columns[0]

    print(f"Using column '{filename_column}' as filename")

    for _, row in train_labels.iterrows():
        base_filename = str(row[filename_column])

        # Try to find the actual file with different extensions
        found_file = None
        possible_extensions = ['.png', '.jpg', '.jpeg', '.docx', '.pdf']

        for ext in possible_extensions:
            test_path = pl.Path(f"data/train/{base_filename}{ext}")
            if test_path.exists():
                found_file = test_path
                break

        # Also try the filename as-is (in case it already has extension)
        if found_file is None:
            test_path = pl.Path(f"data/train/{base_filename}")
            if test_path.exists():
                found_file = test_path

        if found_file is None:
            print(f"Warning: File {base_filename} not found with any extension")
            continue

        try:
            # Extract text and bounding boxes based on file type
            if found_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                extracted_data = extract_from_image(found_file)
            elif found_file.suffix.lower() == '.docx':
                extracted_data = extract_from_docx(found_file)
            else:
                print(f"Warning: Unsupported file type {found_file.suffix}")
                continue

            # Create training sample with ground truth labels
            sample = {
                'filename': found_file.name,
                'words': extracted_data['words'],
                'bboxes': extracted_data['bboxes'],
                'ground_truth': {
                    'agreement_value': str(row.get('aggrement_value', '')),  # Note: typo in CSV
                    'agreement_start_date': str(row.get('aggrement_start_date', '')),
                    'agreement_end_date': str(row.get('aggrement_end_date', '')),
                    'renewal_notice_days': str(row.get('renewal_notice_(days)', '')),
                    'party_one': str(row.get('party_one', '')),
                    'party_two': str(row.get('party_two', ''))
                }
            }
            training_samples.append(sample)
            print(f"✓ Processed {found_file.name}")

        except Exception as e:
            print(f"✗ Error processing {found_file.name}: {e}")

    print(f"Successfully loaded {len(training_samples)} training samples")
    return training_samples


def extract_from_image(file_path: pl.Path) -> Dict[str, Any]:
    """Extract text from image using OCR"""
    image = Image.open(file_path)

    # Extract full text
    full_text = pytesseract.image_to_string(image)

    # Get word-level bounding boxes
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    words = []
    boxes = []

    for i, text in enumerate(data['text']):
        if text.strip() and int(data['conf'][i]) > 30:
            words.append(text.strip())
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            boxes.append([x, y, x + w, y + h])

    return {
        'words': words,
        'bboxes': normalize_bboxes(boxes, image.width, image.height),
        'full_text': full_text
    }


def extract_from_docx(file_path: pl.Path) -> Dict[str, Any]:
    """Extract text from DOCX file"""
    doc = Document(file_path)
    full_text = ""
    words = []

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            full_text += paragraph.text + "\n"
            words.extend(paragraph.text.split())

    # Create dummy bounding boxes for DOCX
    dummy_boxes = create_dummy_bboxes(words)

    return {
        'words': words,
        'bboxes': dummy_boxes,
        'full_text': full_text
    }


def normalize_bboxes(boxes: List[List[int]], img_width: int, img_height: int) -> List[List[int]]:
    """Normalize bounding boxes to 0-1000 scale for LayoutLMv3"""
    normalized = []
    for box in boxes:
        x1, y1, x2, y2 = box
        norm_x1 = int((x1 / img_width) * 1000)
        norm_y1 = int((y1 / img_height) * 1000)
        norm_x2 = int((x2 / img_width) * 1000)
        norm_y2 = int((y2 / img_height) * 1000)
        normalized.append([norm_x1, norm_y1, norm_x2, norm_y2])
    return normalized


def create_dummy_bboxes(words: List[str]) -> List[List[int]]:
    """Create dummy bounding boxes for DOCX words"""
    boxes = []
    words_per_line = 10
    word_width = 1000 // words_per_line
    line_height = 50

    for i, word in enumerate(words):
        line_num = i // words_per_line
        word_pos = i % words_per_line

        x1 = word_pos * word_width
        y1 = line_num * line_height
        x2 = min(x1 + len(word) * 12, 1000)
        y2 = min(y1 + line_height, 1000)

        boxes.append([x1, y1, x2, y2])

    return boxes
