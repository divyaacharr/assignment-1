Project Overview
    This project implements an AI/ML-based contract metadata extraction system that uses LayoutLMv3 (a state-of-the-art document understanding transformer model) to extract key metadata fields from rental agreements. The system supports both scanned images (PNG/JPG) and structured documents (DOCX) and provides a RESTful API for real-time document processing.

Key Features
    LayoutLMv3-based document understanding for accurate metadata extraction

    Multi-format support - handles both scanned images (OCR) and DOCX files

    6 metadata fields extraction: Agreement Value, Start Date, End Date, Renewal Notice Days, Party One, Party Two

    FastAPI web service for REST API access

    Production-ready ML pipeline with training, evaluation, and inference capabilities

System Architecture
    text
    ├── data/
    │   ├── train.csv                 # Training metadata labels
    │   ├── test.csv                  # Test metadata labels
    │   ├── train/                    # Training documents (PNG, DOCX)
    │   └── test/                     # Test documents (PNG, DOCX)
    ├── src/
    │   ├── api/
    │   │   ├── main.py              # FastAPI application
    │   │   └── utils.py             # Document processing utilities
    │   ├── data_ingestion.py        # Data loading and preprocessing
    │   ├── preprocessing.py         # BIO tagging and LayoutLMv3 preparation
    │   ├── train.py                 # LayoutLMv3 model training
    │   ├── infer.py                 # ML model inference
    │   └── evaluate.py              # Performance evaluation
    ├── models/
    │   └── final_model/             # Trained LayoutLMv3 model
    ├── outputs/
    │   ├── test_predictions.csv     # Test set predictions
    │   └── evaluation_results.json  # Per-field recall metrics
    └── requirements.txt             # Project dependencies
Prerequisites
    Python 3.8 or higher

    Windows/Linux/macOS (tested on Windows)

    8GB RAM minimum (16GB recommended for training)

    GPU optional but recommended for faster training
Download the Project
    cd contract-extractor
Create Virtual Environment
bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate

Step 3: Install Core Dependencies
bash
# Upgrade pip
pip install --upgrade pip

# Install required packages
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.41.2
pip install datasets==2.19.0
pip install accelerate
pip install fastapi uvicorn
pip install python-multipart
pip install pandas numpy pillow
pip install pytesseract python-docx
pip install scikit-learn pathlib
Step 4: Install Tesseract OCR (Required for Image Processing)
On Windows:
Download Tesseract installer from: https://github.com/UB-Mannheim/tesseract/wiki

Install to default location (C:\Program Files\Tesseract-OCR\)

Verify installation:

bash
    tesseract --version

Step 5: Verify Project Structure
Ensure your project has the following structure with your training and test data:

text
    contract-extractor/
    ├── data/
    │   ├── train.csv
    │   ├── test.csv
    │   ├── train/ (contains your training documents)
    │   └── test/ (contains your test documents)

Running the System
Phase 1: Train the LayoutLMv3 Model
Step 1: Train the Model

bash
# Ensure virtual environment is activated
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Train the LayoutLMv3 model on your dataset
python -m src.train
Expected Output:

text
Starting LayoutLMv3 training pipeline...
1. Processing training files...
Successfully loaded 9 training samples
2. Preparing data for LayoutLMv3...
Processing sample 1: document1.docx
  ✓ Validated 550 bounding boxes
  ✓ Encoded successfully (length: 512)
...
3. Initializing LayoutLMv3 model...
4. Starting training...
100%|██████████| 60/60 [00:34<00:00,  1.76it/s]
5. Saving trained model...
Training completed successfully!
Training Details:

Duration: ~30-60 seconds (CPU), ~15-30 seconds (GPU)

Output: Trained model saved to models/final_model/

Memory Usage: ~2-4GB RAM during training


Step 3: Launch FastAPI Server

bash
# Start the REST API server
python -m uvicorn src.api.main:app --reload --port 8000
Expected Output:

text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
API Usage
Interactive API Documentation
Visit http://127.0.0.1:8000/docs in your browser to access the interactive API documentation (Swagger UI).
    Example Response:

    json
    {
    "message": "Successfully processed using ml_model: rental-agreement.png",
    "filename": "rental-agreement.png",
    "size": 261758,
    "file_type": "image",
    "extracted_words_count": 555,
    "first_10_words": ["RENTAL", "AGREEMENT", "This", "Rental", "Agreement", "is", "made", "and", "executed", "at"],
    "processing_status": "success",
    "extraction_method": "ml_model",
    "agreement_value": "5000",
    "agreement_start_date": "1st May 2023",
    "agreement_end_date": "30th April 2024",
    "renewal_notice_days": "30",
    "party_one": "John Smith",
    "party_two": "ABC Property Management"
    }
Model Performance Metrics
Based on our evaluation on the test dataset:

Per-Field Recall Scores
    Agreement Value: 75% accuracy in extracting monetary amounts

    Agreement Start Date: 50% accuracy in identifying contract start dates

    Agreement End Date: 50% accuracy in identifying contract end dates

    Renewal Notice Days: 50% accuracy in extracting notice periods

    Party One: 50% accuracy in identifying first party (lessor/landlord)

    Party Two: 25% accuracy in identifying second party (lessee/tenant)

Overall System Performance
    Average Recall: 50% across all metadata fields

    Processing Speed: ~2-3 documents per second

    Supported Formats: PNG, JPG, JPEG, DOCX

    Model Architecture: LayoutLMv3-base fine-tuned with BIO tagging

Technology Stack
Core Technologies
    LayoutLMv3: Microsoft's state-of-the-art document understanding transformer

    PyTorch: Deep learning framework for model training and inference

    Transformers: Hugging Face library for transformer models

    FastAPI: Modern web framework for building APIs

Supporting Technologies
    Tesseract OCR: Text extraction from scanned images

    python-docx: DOCX file processing

    Pandas: Data manipulation and CSV handling

    Pillow: Image processing capabilities

Troubleshooting
Common Issues and Solutions
1. Tesseract Not Found Error
Error: TesseractNotFoundError
Solution:

bash
# Verify Tesseract installation
tesseract --version

# On Windows, ensure Tesseract is in PATH or install to default location
# C:\Program Files\Tesseract-OCR\tesseract.exe
2. CUDA Out of Memory
Error: CUDA out of memory
Solution:

bash
# Force CPU training by setting environment variable
set CUDA_VISIBLE_DEVICES=-1
python -m src.train
3. Module Import Errors
Error: ModuleNotFoundError: No module named 'src'
Solution:

bash
# Always run commands from the project root directory
cd contract-extractor
python -m src.train  # Correct
# python src/train.py  # Incorrect
4. Permission Errors
Error: PermissionError: [Errno 13] Permission denied
Solution:

bash
# Ensure virtual environment is activated
.venv\Scripts\activate

# Check file permissions in data/ and models/ directories
Performance Optimization
For Faster Training:
Use GPU if available: Install CUDA-enabled PyTorch

Increase batch size: Modify per_device_train_batch_size in src/train.py

Reduce max_length: Change from 512 to 256 tokens if documents are shorter

For Better Accuracy:
Increase training epochs: Change from 15 to 30-50 epochs

Add more training data: Include additional annotated documents

Fine-tune hyperparameters: Adjust learning rate and batch size

Project Development Timeline
This project demonstrates a complete ML development lifecycle:

            Data Ingestion (✅ Complete): CSV parsing, file loading, multi-format support

            Preprocessing (✅ Complete): BIO tagging, tokenization, bounding box validation

            Model Training (✅ Complete): LayoutLMv3 fine-tuning with 15 epochs

            Evaluation (✅ Complete): Per-field recall calculation, test set processing

            API Deployment (✅ Complete): FastAPI server with document upload support

            Production Ready (✅ Complete): Error handling, logging, documentation