import os
import json
import csv
import logging
import argparse
from pathlib import Path
from tqdm import tqdm
from pipeline import TwoStagePipeline

_PROJECT_ROOT = Path(__file__).parent
_DEFAULT_MODELS_PATH = str(_PROJECT_ROOT / "gnr_final_project" / "models")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

VALID_PREDICTIONS = {1, 2, 3, 4, 5}
_LETTER_TO_DIGIT = {"A": 1, "B": 2, "C": 3, "D": 4}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--models_base_path", type=str, default=_DEFAULT_MODELS_PATH)
    parser.add_argument("--n_samples", type=int, default=3)
    parser.add_argument("--confidence_threshold", type=float, default=0.66)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    image_paths = sorted((Path(args.test_dir) / "images").glob("*.png"))
    logger.info(f"Found {len(image_paths)} PNG images in {args.test_dir}/images")

    pipeline = TwoStagePipeline(models_base_path=args.models_base_path)

    extractions = []

    pipeline.load_vl()
    for image_path in tqdm(image_paths, desc="Pass 1: Extraction"):
        image_name = image_path.name
        logger.info(f"Extracting {image_name}")
        result = pipeline.extract_question(str(image_path))
        extractions.append({"image_name": image_name, **result})

    extractions_path = Path(args.output_dir) / "extractions.jsonl"
    with open(extractions_path, "w", encoding="utf-8") as f:
        for ex in extractions:
            f.write(json.dumps(ex) + "\n")
    logger.info(f"Saved extractions to {extractions_path}")

    pipeline.free_vl_model()

    predictions = []
    failed_completions = []

    pipeline.load_reasoner()
    for ex in tqdm(extractions, desc="Pass 2: Reasoning"):
        image_name = ex["image_name"]
        if ex.get("extraction_failed", False):
            predictions.append({
                "image_name": image_name,
                "extracted_question": ex.get("question", ""),
                "extracted_options": ex.get("options", {}),
                "all_answers": [],
                "majority_letter": None,
                "confidence": 0.0,
                "prediction": 5,
                "reason": "extraction_failed",
            })
            failed_completions.append({
                "image_name": image_name,
                "reason": "extraction_failed",
                "extracted_question": ex.get("question", ""),
                "extracted_options": ex.get("options", {}),
                "raw_completions": [],
                "all_answers": [],
                "majority_letter": None,
                "confidence": 0.0,
            })
            continue

        logger.info(f"Solving {image_name}")
        solving = pipeline.solve_question(
            ex["question"],
            ex["options"],
            n_samples=args.n_samples,
            max_new_tokens=args.max_new_tokens,
        )

        if solving["majority"] is None:
            prediction, reason = 5, "no_valid_answer"
        elif solving["valid_count"] == 0:
            prediction, reason = 5, "no_valid_answer"
        elif solving["confidence"] < args.confidence_threshold:
            prediction, reason = 5, "low_confidence"
        else:
            prediction, reason = _LETTER_TO_DIGIT[solving["majority"]], "answered"

        predictions.append({
            "image_name": image_name,
            "extracted_question": ex["question"],
            "extracted_options": ex["options"],
            "all_answers": solving["answers"],
            "majority_letter": solving["majority"],
            "confidence": solving["confidence"],
            "prediction": prediction,
            "reason": reason,
        })
        if reason != "answered":
            failed_completions.append({
                "image_name": image_name,
                "reason": reason,
                "extracted_question": ex["question"],
                "extracted_options": ex["options"],
                "raw_completions": solving["raw_completions"],
                "all_answers": solving["answers"],
                "majority_letter": solving["majority"],
                "confidence": solving["confidence"],
            })
    pipeline.free_reasoner()

    for row in predictions:
        if row["prediction"] not in VALID_PREDICTIONS:
            logger.warning(f"Invalid prediction {row['prediction']} for {row['image_name']}, forcing to 5")
            row["prediction"] = 5

    failed_path = Path(args.output_dir) / "failed_completions.jsonl"
    with open(failed_path, "w", encoding="utf-8") as f:
        for rec in failed_completions:
            f.write(json.dumps(rec) + "\n")
    logger.info(f"Saved {len(failed_completions)} failed records to {failed_path}")

    json_output_path = Path(args.output_dir) / "predictions.json"
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    logger.info(f"Saved full traces to {json_output_path}")

    csv_output_path = Path(args.output_dir) / "predictions.csv"
    with open(csv_output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "prediction", "confidence", "reason"])
        writer.writeheader()
        for row in predictions:
            writer.writerow({
                "image_name": row["image_name"],
                "prediction": row["prediction"],
                "confidence": row["confidence"],
                "reason": row["reason"],
            })
    logger.info(f"Saved CSV to {csv_output_path}")

    submission_path = _PROJECT_ROOT / "submission.csv"
    with open(submission_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "prediction"])
        writer.writeheader()
        for row in predictions:
            writer.writerow({"image_name": row["image_name"], "prediction": row["prediction"]})
    logger.info(f"Saved submission to {submission_path.resolve()}")

    total = len(predictions)
    answered = sum(1 for r in predictions if r["reason"] == "answered")
    skipped = total - answered
    reason_counts = {}
    for r in predictions:
        reason_counts[r["reason"]] = reason_counts.get(r["reason"], 0) + 1
    answered_confidences = [r["confidence"] for r in predictions if r["reason"] == "answered"]
    mean_confidence = sum(answered_confidences) / len(answered_confidences) if answered_confidences else 0.0

    print("\n=== Summary ===")
    print(f"Total images     : {total}")
    print(f"Answered         : {answered}")
    print(f"Skipped          : {skipped}")
    print(f"Reason breakdown : {reason_counts}")
    print(f"Mean confidence (answered): {mean_confidence:.3f}")


if __name__ == "__main__":
    main()
