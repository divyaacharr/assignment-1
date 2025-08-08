# src/evaluate.py - Fixed version
import pandas as pd
from pathlib import Path
from src.data_ingestion import extract_from_image, extract_from_docx
from src.infer import predict_single_document
from typing import Dict, List
import json


def calculate_per_field_recall():
    """Calculate per-field recall as specified in assignment"""

    # Load test labels with column cleaning
    test_labels = pd.read_csv('data/test.csv')

    # Debug: Print actual column names
    print(f"Actual CSV columns: {list(test_labels.columns)}")

    # Clean column names (same as training script)
    test_labels.columns = test_labels.columns.str.strip().str.lower().str.replace(' ', '_')

    print(f"Cleaned columns: {list(test_labels.columns)}")

    field_names = ['aggrement_value', 'aggrement_start_date', 'aggrement_end_date',
                   'renewal_notice_(days)', 'party_one', 'party_two']

    field_metrics = {field: {'true': 0, 'false': 0} for field in field_names}
    predictions = []

    # Auto-detect filename column
    filename_column = None
    for col in test_labels.columns:
        if 'file' in col.lower():
            filename_column = col
            break

    if filename_column is None:
        filename_column = test_labels.columns[0]

    print(f"Using column '{filename_column}' as filename")

    for _, row in test_labels.iterrows():
        base_filename = str(row[filename_column])  # Use detected column name

        # Try to find the actual file with different extensions
        found_file = None
        possible_extensions = ['.png', '.jpg', '.jpeg', '.docx', '.pdf']

        for ext in possible_extensions:
            test_path = Path(f"data/test/{base_filename}{ext}")
            if test_path.exists():
                found_file = test_path
                break

        # Also try the filename as-is
        if found_file is None:
            test_path = Path(f"data/test/{base_filename}")
            if test_path.exists():
                found_file = test_path

        if found_file is None:
            print(f"Warning: Test file {base_filename} not found with any extension")
            continue

        try:
            # Extract text and bounding boxes
            if found_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                extracted_data = extract_from_image(found_file)
            elif found_file.suffix.lower() == '.docx':
                extracted_data = extract_from_docx(found_file)
            else:
                print(f"Warning: Unsupported file type {found_file.suffix}")
                continue

            # Get ML predictions
            predicted_metadata = predict_single_document(
                extracted_data['words'],
                extracted_data['bboxes']
            )

            # Compare with ground truth for each field
            for field in field_names:
                ground_truth = str(row.get(field, '')).strip()
                predicted = str(predicted_metadata.get(field.replace('_', '_'), '')).strip()

                # Handle the column name mapping
                if field == 'renewal_notice_(days)':
                    predicted = str(predicted_metadata.get('renewal_notice_days', '')).strip()
                elif field.startswith('aggrement_'):
                    # Map aggrement_* to agreement_*
                    mapped_field = field.replace('aggrement_', 'agreement_')
                    predicted = str(predicted_metadata.get(mapped_field, '')).strip()
                else:
                    predicted = str(predicted_metadata.get(field, '')).strip()

                if ground_truth.lower() == predicted.lower() and ground_truth != '':
                    field_metrics[field]['true'] += 1
                else:
                    field_metrics[field]['false'] += 1

            # Store prediction for submission
            prediction_row = {
                'filename': found_file.name,
                'agreement_value': predicted_metadata.get('agreement_value', ''),
                'agreement_start_date': predicted_metadata.get('agreement_start_date', ''),
                'agreement_end_date': predicted_metadata.get('agreement_end_date', ''),
                'renewal_notice_days': predicted_metadata.get('renewal_notice_days', ''),
                'party_one': predicted_metadata.get('party_one', ''),
                'party_two': predicted_metadata.get('party_two', '')
            }
            predictions.append(prediction_row)

            print(f"✓ Evaluated {found_file.name}")

        except Exception as e:
            print(f"✗ Error evaluating {found_file.name}: {e}")

    # Calculate recall scores
    recall_scores = {}
    for field in field_names:
        true_count = field_metrics[field]['true']
        false_count = field_metrics[field]['false']
        total = true_count + false_count

        if total > 0:
            recall = true_count / total
        else:
            recall = 0.0

        recall_scores[field] = {
            'recall': recall,
            'true_matches': true_count,
            'total_cases': total
        }

    # Create outputs directory
    Path("outputs").mkdir(exist_ok=True)

    # Save predictions CSV
    predictions_df = pd.DataFrame(predictions)
    predictions_df.to_csv('outputs/test_predictions.csv', index=False)

    # Save evaluation results
    with open('outputs/evaluation_results.json', 'w') as f:
        json.dump(recall_scores, f, indent=2)

    # Print results
    print("\n" + "=" * 50)
    print("PER-FIELD RECALL EVALUATION RESULTS")
    print("=" * 50)

    overall_recall = []
    for field, metrics in recall_scores.items():
        recall = metrics['recall']
        overall_recall.append(recall)
        print(f"{field:25}: {recall:.3f} ({metrics['true_matches']}/{metrics['total_cases']})")

    avg_recall = sum(overall_recall) / len(overall_recall) if overall_recall else 0
    print(f"\nAverage Recall: {avg_recall:.3f}")
    print(f"\nPredictions saved to: outputs/test_predictions.csv")
    print(f"Detailed results saved to: outputs/evaluation_results.json")

    return recall_scores


if __name__ == "__main__":
    calculate_per_field_recall()
