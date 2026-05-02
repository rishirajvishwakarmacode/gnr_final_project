import argparse
import logging
import pprint
from pipeline import TwoStagePipeline

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="/users/student/pg/pg25/adithi/Projkt/maynprojkt/test/question_1.png")
    parser.add_argument("--models_base_path", type=str, default="/janaki/backup/users/student/pg/pg25/adithi/models")
    parser.add_argument("--n_samples", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.models_base_path == "REPLACE_ME":
        raise SystemExit("ERROR: --models_base_path is still 'REPLACE_ME'. Pass the path to the directory containing model subdirs.")

    pipeline = TwoStagePipeline(models_base_path=args.models_base_path)

    result = pipeline.predict(
        args.image,
        n_samples=args.n_samples,
    )

    if result.get("reason") == "extraction_failed":
        print("\n=== RAW VL MODEL OUTPUT (extraction failed) ===")
        print(repr(result.get("raw_output", "")))
        print("=== END RAW OUTPUT ===")

    print("\n=== Extracted Question ===")
    print(result["extracted_question"])
    print("\n=== Extracted Options ===")
    pprint.pprint(result["extracted_options"])
    print("\n=== Voting Results ===")
    print(f"Individual answers : {result['all_answers']}")
    print(f"Majority letter    : {result['majority_letter']}")
    print(f"Confidence         : {result['confidence']:.3f}")
    print("\n=== Final Prediction ===")
    print(f"Prediction : {result['prediction']}  (reason: {result['reason']})")


if __name__ == "__main__":
    main()
