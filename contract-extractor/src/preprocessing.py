# src/preprocessing.py - Complete version with bounding box validation
from transformers import AutoTokenizer, LayoutLMv3TokenizerFast
import torch
from typing import Dict, List, Any
import re


def validate_and_fix_bboxes(bboxes: List[List[int]], max_coord: int = 1000) -> List[List[int]]:
    """Validate and fix bounding box coordinates"""
    fixed_bboxes = []

    for bbox in bboxes:
        x1, y1, x2, y2 = bbox

        # Clip coordinates to valid range [0, max_coord]
        x1 = max(0, min(x1, max_coord))
        y1 = max(0, min(y1, max_coord))
        x2 = max(0, min(x2, max_coord))
        y2 = max(0, min(y2, max_coord))

        # Ensure x2 > x1 and y2 > y1
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1

        # Final clipping after adjustment
        x2 = min(x2, max_coord)
        y2 = min(y2, max_coord)

        fixed_bboxes.append([x1, y1, x2, y2])

    return fixed_bboxes


class BIOTagger:
    """Convert ground truth labels to BIO token-level tags"""

    def __init__(self):
        self.label_map = {
            'O': 0,
            'B-AVALUE': 1, 'I-AVALUE': 2,
            'B-SDATE': 3, 'I-SDATE': 4,
            'B-EDATE': 5, 'I-EDATE': 6,
            'B-NOTICE': 7, 'I-NOTICE': 8,
            'B-PARTY1': 9, 'I-PARTY1': 10,
            'B-PARTY2': 11, 'I-PARTY2': 12
        }
        self.id2label = {v: k for k, v in self.label_map.items()}

    def create_bio_labels(self, words: List[str], ground_truth: Dict[str, str]) -> List[int]:
        """Create BIO labels for words based on ground truth"""
        labels = ['O'] * len(words)

        # Map ground truth values to BIO tags
        field_mapping = {
            'agreement_value': ('AVALUE', ground_truth.get('agreement_value', '')),
            'agreement_start_date': ('SDATE', ground_truth.get('agreement_start_date', '')),
            'agreement_end_date': ('EDATE', ground_truth.get('agreement_end_date', '')),
            'renewal_notice_days': ('NOTICE', ground_truth.get('renewal_notice_days', '')),
            'party_one': ('PARTY1', ground_truth.get('party_one', '')),
            'party_two': ('PARTY2', ground_truth.get('party_two', ''))
        }

        for field_name, (bio_prefix, value) in field_mapping.items():
            if value and str(value).strip() and str(value).strip() != 'nan':
                self._tag_value_in_text(words, labels, str(value).strip(), bio_prefix)

        # Convert to numeric labels
        return [self.label_map[label] for label in labels]

    def _tag_value_in_text(self, words: List[str], labels: List[str], value: str, bio_prefix: str):
        """Tag specific value in word list with BIO labels"""
        value_words = value.upper().split()
        if not value_words:
            return

        words_upper = [w.upper() for w in words]

        # Find matching sequences
        for i in range(len(words_upper) - len(value_words) + 1):
            match = True
            for j, value_word in enumerate(value_words):
                if not self._words_match(words_upper[i + j], value_word):
                    match = False
                    break

            if match:
                # Tag the matching sequence
                labels[i] = f'B-{bio_prefix}'
                for j in range(1, len(value_words)):
                    if i + j < len(labels):
                        labels[i + j] = f'I-{bio_prefix}'
                break

    def _words_match(self, word1: str, word2: str) -> bool:
        """Check if two words match (with some flexibility)"""
        clean1 = re.sub(r'[^\w]', '', word1)
        clean2 = re.sub(r'[^\w]', '', word2)
        return clean1 == clean2 or clean1 in clean2 or clean2 in clean1


def prepare_training_data(training_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Prepare data for LayoutLMv3 training with bbox validation"""

    tokenizer = LayoutLMv3TokenizerFast.from_pretrained("microsoft/layoutlmv3-base")
    bio_tagger = BIOTagger()
    prepared_samples = []

    print(f"Preparing {len(training_samples)} samples for training...")

    for i, sample in enumerate(training_samples):
        words = sample['words']
        boxes = sample['bboxes']
        ground_truth = sample['ground_truth']

        print(f"Processing sample {i + 1}: {sample['filename']}")
        print(f"  Words: {len(words)}")

        # VALIDATE AND FIX BOUNDING BOXES
        boxes = validate_and_fix_bboxes(boxes)
        print(f"  ✓ Validated {len(boxes)} bounding boxes")

        # Create BIO labels
        bio_labels = bio_tagger.create_bio_labels(words, ground_truth)

        # Manual tokenization for LayoutLMv3
        input_ids = []
        attention_mask = []
        bbox = []
        labels = []

        # Add CLS token
        input_ids.append(tokenizer.cls_token_id)
        attention_mask.append(1)
        bbox.append([0, 0, 0, 0])
        labels.append(0)

        # Process each word
        for word, box, label in zip(words, boxes, bio_labels):
            # Tokenize the word
            word_tokens = tokenizer.tokenize(word)
            word_ids = tokenizer.convert_tokens_to_ids(word_tokens)

            if not word_ids:
                continue

            # Add tokens for this word
            for j, token_id in enumerate(word_ids):
                input_ids.append(token_id)
                attention_mask.append(1)
                bbox.append(box)  # Now using validated bbox

                # First subtoken gets the original label, rest get I- or O
                if j == 0:
                    labels.append(label)
                else:
                    if label != 0:
                        bio_label = bio_tagger.id2label[label]
                        if bio_label.startswith('B-'):
                            i_label = bio_label.replace('B-', 'I-')
                            labels.append(bio_tagger.label_map[i_label])
                        else:
                            labels.append(label)
                    else:
                        labels.append(0)

        # Add SEP token
        input_ids.append(tokenizer.sep_token_id)
        attention_mask.append(1)
        bbox.append([0, 0, 0, 0])
        labels.append(0)

        # Truncate or pad to max_length
        max_length = 512

        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            bbox = bbox[:max_length]
            labels = labels[:max_length]
        else:
            pad_length = max_length - len(input_ids)
            input_ids.extend([tokenizer.pad_token_id] * pad_length)
            attention_mask.extend([0] * pad_length)
            bbox.extend([[0, 0, 0, 0]] * pad_length)
            labels.extend([0] * pad_length)

        # FINAL VALIDATION: Ensure all bbox coordinates are valid
        for k, box in enumerate(bbox):
            x1, y1, x2, y2 = box
            if not (0 <= x1 <= 1000 and 0 <= y1 <= 1000 and 0 <= x2 <= 1000 and 0 <= y2 <= 1000):
                bbox[k] = [0, 0, 1, 1]  # Replace invalid bbox with minimal valid box
            if x2 <= x1 or y2 <= y1:
                bbox[k] = [x1, y1, x1 + 1, y1 + 1]  # Ensure valid dimensions

        # Convert to tensors
        prepared_sample = {
            'input_ids': torch.tensor(input_ids).unsqueeze(0),
            'attention_mask': torch.tensor(attention_mask).unsqueeze(0),
            'bbox': torch.tensor(bbox).unsqueeze(0),
            'labels': torch.tensor(labels).unsqueeze(0)
        }

        prepared_samples.append(prepared_sample)
        print(f"  ✓ Encoded successfully (length: {len(input_ids)})")

    return {
        'samples': prepared_samples,
        'label_map': bio_tagger.label_map,
        'id2label': bio_tagger.id2label
    }
