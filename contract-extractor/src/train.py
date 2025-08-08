# src/train.py
from transformers import (
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
    AutoProcessor
)
import torch
from torch.utils.data import Dataset
from sklearn.metrics import precision_recall_fscore_support
import numpy as np
from src.data_ingestion import process_training_files
from src.preprocessing import prepare_training_data
import os


class RentalAgreementDataset(Dataset):
    """Custom dataset for rental agreement NER"""

    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.encodings.items()}

    def __len__(self):
        return len(self.encodings['input_ids'])


def compute_metrics(eval_pred):
    """Compute precision, recall, F1 for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    # Remove ignored index (special tokens)
    predictions = predictions[labels != -100].flatten()
    labels = labels[labels != -100].flatten()

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


def train_layoutlmv3_model():
    """Main training function"""
    print("Starting LayoutLMv3 training pipeline...")

    # Steps 1-2: Process and prepare data
    training_samples = process_training_files()
    if len(training_samples) == 0:
        print("ERROR: No training samples found!")
        return None

    print(f"Loaded {len(training_samples)} training samples")

    prepared_data = prepare_training_data(training_samples)
    samples = prepared_data['samples']

    # Split into train/validation
    split_idx = int(0.8 * len(samples))
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]

    # Create datasets by concatenating tensors
    train_encodings = {
        'input_ids': torch.cat([s['input_ids'] for s in train_samples], dim=0),
        'attention_mask': torch.cat([s['attention_mask'] for s in train_samples], dim=0),
        'bbox': torch.cat([s['bbox'] for s in train_samples], dim=0),
        'labels': torch.cat([s['labels'] for s in train_samples], dim=0)
    }

    val_encodings = {
        'input_ids': torch.cat([s['input_ids'] for s in val_samples], dim=0) if val_samples else torch.empty(0, 512,
                                                                                                             dtype=torch.long),
        'attention_mask': torch.cat([s['attention_mask'] for s in val_samples], dim=0) if val_samples else torch.empty(
            0, 512, dtype=torch.long),
        'bbox': torch.cat([s['bbox'] for s in val_samples], dim=0) if val_samples else torch.empty(0, 512, 4,
                                                                                                   dtype=torch.long),
        'labels': torch.cat([s['labels'] for s in val_samples], dim=0) if val_samples else torch.empty(0, 512,
                                                                                                       dtype=torch.long)
    }

    train_dataset = RentalAgreementDataset(train_encodings)
    val_dataset = RentalAgreementDataset(val_encodings) if val_samples else None

    # Step 5: Initialize model
    print("3. Initializing LayoutLMv3 model...")
    id2label = prepared_data['id2label']
    label2id = {v: k for k, v in id2label.items()}

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base",
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id
    )

    # Step 6: Training configuration
    training_args = TrainingArguments(
        output_dir='models/layoutlmv3-rental-agreement',
        num_train_epochs=15,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='logs',
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        learning_rate=5e-5,
    )

    # Step 7: Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Step 8: Train the model
    print("4. Starting training...")
    trainer.train()

    # Step 9: Save the final model
    print("5. Saving trained model...")
    model.save_pretrained("models/final_model")

    # Save processor and label mappings
    processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base")
    processor.save_pretrained("models/final_model")

    import json
    with open("models/final_model/label_mappings.json", "w") as f:
        json.dump({
            'id2label': id2label,
            'label2id': label2id
        }, f)

    print("Training completed successfully!")
    return trainer


if __name__ == "__main__":
    train_layoutlmv3_model()
