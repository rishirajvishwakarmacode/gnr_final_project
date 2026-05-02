import ast
import gc
import json
import logging
import re
import time
import torch
from collections import Counter
from PIL import Image
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)
from qwen_vl_utils import process_vision_info

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_EXTRACTION_PROMPT = (
    "You are an expert at reading exam question images. Extract the question and the four options "
    "exactly as written. Preserve all mathematical notation, LaTeX, code blocks, and formatting. "
    "Output ONLY a valid JSON object with this exact structure and nothing else:\n"
    '{"question": "<full question text>", "options": {"A": "<option A>", "B": "<option B>", '
    '"C": "<option C>", "D": "<option D>"}}'
)

_SYSTEM_PROMPT = (
    "You are an expert at solving multiple-choice deep learning and machine learning questions. "
    "Think through each problem carefully and select the best answer."
)

_FAILED_EXTRACTION = {
    "question": "",
    "options": {"A": "", "B": "", "C": "", "D": ""},
    "extraction_failed": True,
}


def fix_latex_json(text):
    result = []
    i = 0
    valid_escapes = set('"\\/bfnrtu')
    while i < len(text):
        ch = text[i]
        if ch == '\\':
            if i + 1 < len(text) and text[i + 1] in valid_escapes:
                result.append(ch)
                if i + 1 < len(text):
                    result.append(text[i + 1])
                i += 2
            else:
                result.append('\\\\')
                i += 1
        else:
            result.append(ch)
            i += 1
    return ''.join(result)


def parse_vl_json(raw_text):
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fixed = fix_latex_json(text)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
    return None


def is_valid_extraction(parsed):
    if not isinstance(parsed, dict):
        return False
    if "question" not in parsed or "options" not in parsed:
        return False
    if not isinstance(parsed["question"], str) or len(parsed["question"]) == 0:
        return False
    if not isinstance(parsed["options"], dict):
        return False
    for key in ["A", "B", "C", "D"]:
        if key not in parsed["options"]:
            return False
        if not isinstance(parsed["options"][key], str) or len(parsed["options"][key]) == 0:
            return False
    return True


def _strip_json_fences(text):
    stripped = text.strip()
    stripped = re.sub(r"^```json\s*", "", stripped)
    stripped = re.sub(r"^```\s*", "", stripped)
    stripped = re.sub(r"```\s*$", "", stripped)
    return stripped.strip()


def extract_answer_letter(text):
    if not text:
        return None
    patterns = [
        r"Final\s+[Aa]nswer:\s*\(?([ABCD])\)?",
        r"Answer:\s*\(?([ABCD])\)?",
        r"(?i)the\s+answer\s+is\s*\(?([ABCD])\)?",
        r"(?i)correct\s+(?:answer|option|choice)\s+is\s*\(?([ABCD])\)?",
        r"(?i)final\s+answer\s*:?\s*\(?([ABCD])\)?",
        r"\b\(?([ABCD])\)?\s+is\s+(?:the\s+)?correct",
        r"(?i)option\s+\(?([ABCD])\)?\s+is",
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1].upper()
    tail = text[-200:]
    isolated = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", tail)
    if isolated and len(set(isolated)) == 1:
        return isolated[-1]
    return None


class FinalAnswerStopping(StoppingCriteria):
    def __init__(self, tokenizer):
        self.stop_sequences = []
        for letter in ["A", "B", "C", "D"]:
            for prefix in [f"Answer: {letter}", f"Answer:{letter}"]:
                ids = tokenizer.encode(prefix, add_special_tokens=False)
                if ids:
                    self.stop_sequences.append(ids)

    def __call__(self, input_ids, scores, **kwargs):
        seq = input_ids[0].tolist()
        for stop_ids in self.stop_sequences:
            n = len(stop_ids)
            if n > 0 and len(seq) >= n and seq[-n:] == stop_ids:
                return True
        return False


def _resolve_model_path(base):
    p = Path(base)
    if not p.exists():
        raise RuntimeError(f"Model path not found: {base}")
    if (p / "config.json").exists():
        return str(p)
    snapshots = p / "snapshots"
    if snapshots.exists():
        candidates = sorted([d for d in snapshots.iterdir() if d.is_dir()])
        if candidates:
            return str(candidates[-1])
    raise RuntimeError(f"Cannot find config.json under: {base}")


class TwoStagePipeline:
    def __init__(self, models_base_path, device='cuda'):
        if models_base_path == "REPLACE_ME":
            raise RuntimeError(
                "models_base_path is still 'REPLACE_ME' — pass the directory that contains "
                "Qwen2.5-VL-7B-Instruct/ and Qwen2.5-14B-Instruct/ as subdirectories."
            )
        self.models_base_path = models_base_path
        self.device = device
        self.vl_model = None
        self.vl_processor = None
        self.reasoner = None
        self.reasoner_tokenizer = None

        self._vl_model_path = _resolve_model_path(f"{models_base_path}/Qwen2.5-VL-7B-Instruct")
        self._reasoner_model_path = _resolve_model_path(f"{models_base_path}/Qwen2.5-14B-Instruct")
        logging.info(f"VL model path resolved to: {self._vl_model_path}")
        logging.info(f"Reasoner model path resolved to: {self._reasoner_model_path}")

    def load_vl(self):
        t0 = time.time()
        self.vl_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self._vl_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )
        self.vl_processor = AutoProcessor.from_pretrained(
            self._vl_model_path,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        logging.info(f"VL model loaded in {time.time() - t0:.1f}s. VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def load_reasoner(self):
        t0 = time.time()
        self.reasoner_tokenizer = AutoTokenizer.from_pretrained(self._reasoner_model_path, use_fast=True)
        self.reasoner = AutoModelForCausalLM.from_pretrained(
            self._reasoner_model_path,
            torch_dtype=torch.bfloat16,
            device_map={'': 0},
            low_cpu_mem_usage=True,
            attn_implementation='sdpa',
        )
        self.reasoner.eval()
        logging.info(f"Reasoner loaded in {time.time() - t0:.1f}s. VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def free_vl_model(self):
        del self.vl_model
        del self.vl_processor
        self.vl_model = None
        self.vl_processor = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logging.info(f"VL model freed. VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def free_reasoner(self):
        del self.reasoner
        del self.reasoner_tokenizer
        self.reasoner = None
        self.reasoner_tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logging.info(f"Reasoner freed. VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def extract_question(self, image_path) -> dict:
        assert self.vl_model is not None, "Call load_vl() before extract_question()"
        img = Image.open(image_path)
        logging.info(f"Loading image: {image_path}, size={img.size}, mode={img.mode}")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Path(image_path).resolve().as_uri()},
                    {"type": "text", "text": _EXTRACTION_PROMPT},
                ],
            }
        ]

        image_inputs, video_inputs = process_vision_info(messages)
        logging.info(f"process_vision_info returned: {len(image_inputs) if image_inputs else 0} image(s)")

        if not image_inputs:
            logging.error(f"No images processed from {image_path}")
            return {
                "question": "",
                "options": {"A": "", "B": "", "C": "", "D": ""},
                "extraction_failed": True,
                "raw_output": "",
                "reason": "image_processing_failed",
            }

        def _run(prompt_text):
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Path(image_path).resolve().as_uri()},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            text = self.vl_processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = self.vl_processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                output_ids = self.vl_model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=1500,
                )
            generated = output_ids[:, inputs["input_ids"].shape[1]:]
            return self.vl_processor.batch_decode(generated, skip_special_tokens=True)[0]

        output_text = _run(_EXTRACTION_PROMPT)
        logging.warning(f"RAW VL OUTPUT (attempt 1): {repr(output_text)}")
        parsed = parse_vl_json(output_text)

        if not (parsed is not None and is_valid_extraction(parsed)):
            retry_prompt = (
                _EXTRACTION_PROMPT
                + "\nOutput ONLY valid JSON. Escape all backslashes in LaTeX as double backslashes."
                " No markdown fences, no prose, no explanations."
            )
            output_text = _run(retry_prompt)
            logging.warning(f"RAW VL OUTPUT (attempt 2): {repr(output_text)}")
            parsed = parse_vl_json(output_text)

        if parsed is not None and is_valid_extraction(parsed):
            return {"question": parsed["question"], "options": parsed["options"], "extraction_failed": False}

        return {
            "question": "",
            "options": {"A": "", "B": "", "C": "", "D": ""},
            "extraction_failed": True,
            "raw_output": output_text,
        }

    def solve_question(self, question_text, options_dict, n_samples=3, max_new_tokens=2048) -> dict:
        assert self.reasoner is not None, "Call load_reasoner() before solve_question()"
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Question: {question_text}\n\nOptions:\nA. {options_dict['A']}\nB. {options_dict['B']}\n"
                f"C. {options_dict['C']}\nD. {options_dict['D']}\n\n"
                "Work through this step by step concisely. End your response with a line in this exact format:\n"
                "Answer: X\nwhere X is A, B, C, or D."
            )},
        ]
        prompt = self.reasoner_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.reasoner_tokenizer(prompt, return_tensors='pt').to(self.reasoner.device)
        with torch.no_grad():
            gen = self.reasoner.generate(
                **inputs,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n_samples,
                pad_token_id=self.reasoner_tokenizer.eos_token_id,
            )
        prompt_len = inputs['input_ids'].shape[1]
        completions = [
            self.reasoner_tokenizer.decode(gen[i][prompt_len:], skip_special_tokens=True)
            for i in range(n_samples)
        ]
        return self._aggregate_votes(completions, n_samples)

    def _aggregate_votes(self, completions, n_samples):
        answers = []
        for c in completions:
            answers.append(extract_answer_letter(c))
        valid = [a for a in answers if a is not None]
        if not valid:
            return {"answers": answers, "majority": None, "confidence": 0.0, "valid_count": 0, "raw_completions": completions}
        counts = Counter(valid)
        majority, max_count = counts.most_common(1)[0]
        confidence = max_count / n_samples
        return {"answers": answers, "majority": majority, "confidence": confidence, "valid_count": len(valid), "raw_completions": completions}
