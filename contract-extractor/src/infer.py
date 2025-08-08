import torch
from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
import json
from typing import Dict, List, Any
import os


class RentalAgreementPredictor:
    """ML-based predictor for rental agreement metadata"""

    def __init__(self, model_path: str = "models/final_model"):
        self.model_path = model_path
        self.model = None
        self.processor = None
        self.id2label = None
        self.load_model()

    def load_model(self):
        """Load trained model and processor"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Load model
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(self.model_path)
        self.model.eval()

        # FIXED: Create processor with apply_ocr=False since we provide our own words and boxes
        from transformers import LayoutLMv3FeatureExtractor, LayoutLMv3TokenizerFast

        # Initialize components separately with correct configuration
        feature_extractor = LayoutLMv3FeatureExtractor.from_pretrained(
            self.model_path,
            apply_ocr=False  # Critical: Set to False since we provide words and boxes
        )
        tokenizer = LayoutLMv3TokenizerFast.from_pretrained(self.model_path)

        # Create processor with apply_ocr=False
        self.processor = LayoutLMv3Processor(
            feature_extractor=feature_extractor,
            tokenizer=tokenizer
        )

        # Load label mappings
        with open(f"{self.model_path}/label_mappings.json", "r") as f:
            mappings = json.load(f)
            self.id2label = {int(k): v for k, v in mappings['id2label'].items()}

    def predict(self, words: List[str], bboxes: List[List[int]]) -> Dict[str, str]:
        """Predict metadata from words and bounding boxes"""

        # Create a dummy image since LayoutLMv3 expects an image input
        # This is required even when we're not using OCR
        import numpy as np
        from PIL import Image
        dummy_image = Image.fromarray(np.ones((224, 224, 3), dtype=np.uint8) * 255)

        # Prepare input with apply_ocr=False configuration
        try:
            encoding = self.processor(
                images=dummy_image,
                text=words,  # Use 'text' parameter instead of passing words directly
                boxes=bboxes,
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors="pt"
            )
        except Exception as e:
            print(f"Encoding error: {e}")
            # Try alternative approach
            encoding = self.processor.tokenizer(
                words,
                boxes=bboxes,
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors="pt",
                is_split_into_words=True
            )
            # Add dummy pixel values for LayoutLMv3
            encoding['pixel_values'] = torch.ones(1, 3, 224, 224)

        # Run inference
        with torch.no_grad():
            outputs = self.model(**encoding)
            predictions = torch.argmax(outputs.logits, dim=2)

        # Convert predictions to labels
        predicted_labels = [self.id2label.get(pred.item(), 'O') for pred in predictions[0]]

        # Debug output
        print(f"DEBUG: Found {sum(1 for label in predicted_labels if label != 'O')} non-O predictions")
        for i, (word, label) in enumerate(zip(words[:50], predicted_labels[:50])):
            if label != 'O':
                print(f"  Token {i}: '{word}' -> {label}")

        # Extract metadata from BIO tags
        metadata = self.extract_metadata_from_bio_tags(words, predicted_labels)

        return metadata

    def extract_metadata_from_bio_tags(self, words: List[str], labels: List[str]) -> Dict[str, str]:
        """Extract structured metadata from BIO tags"""

        entities = {
            'agreement_value': '',
            'agreement_start_date': '',
            'agreement_end_date': '',
            'renewal_notice_days': '',
            'party_one': '',
            'party_two': ''
        }

        # Mapping from BIO prefixes to entity keys
        bio_to_entity = {
            'AVALUE': 'agreement_value',
            'SDATE': 'agreement_start_date',
            'EDATE': 'agreement_end_date',
            'NOTICE': 'renewal_notice_days',
            'PARTY1': 'party_one',
            'PARTY2': 'party_two'
        }

        current_entity = None
        current_tokens = []

        for i, (word, label) in enumerate(zip(words, labels)):
            if label.startswith('B-'):
                # Save previous entity if exists
                if current_entity and current_tokens:
                    entities[current_entity] = ' '.join(current_tokens)

                # Start new entity
                entity_type = label[2:]  # Remove 'B-' prefix
                if entity_type in bio_to_entity:
                    current_entity = bio_to_entity[entity_type]
                    current_tokens = [word]
                else:
                    current_entity = None
                    current_tokens = []

            elif label.startswith('I-') and current_entity:
                # Continue current entity
                entity_type = label[2:]  # Remove 'I-' prefix
                if entity_type in bio_to_entity and bio_to_entity[entity_type] == current_entity:
                    current_tokens.append(word)
            else:
                # Save current entity if exists
                if current_entity and current_tokens:
                    entities[current_entity] = ' '.join(current_tokens)
                current_entity = None
                current_tokens = []

        # Don't forget the last entity
        if current_entity and current_tokens:
            entities[current_entity] = ' '.join(current_tokens)

        print(f"DEBUG: Final extracted metadata: {entities}")
        return entities


def predict_single_document(words: List[str], bboxes: List[List[int]]) -> Dict[str, str]:
    """Convenience function for single document prediction"""
    predictor = RentalAgreementPredictor()
    return predictor.predict(words, bboxes)
