"""
distill_train.py
=================
Qwen3-32B (INT4 Teacher) -> Qwen3-7B (FP16 Student)

Run inside tmux on your server:
    tmux new -s distill
    cd /opt/qwen && source venv/bin/activate
    python distill_train.py

Output: /opt/qwen/output/final-model
"""

import os, json, logging, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# ── Logging ──
os.makedirs("/opt/qwen/logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("/opt/qwen/logs/distill.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIG — edit if needed
# ─────────────────────────────────────────────

TEACHER_MODEL  = "Qwen/Qwen3-32B"
STUDENT_MODEL  = "Qwen/Qwen2.5-7B-Instruct"

PROMPTS_FILE   = "/opt/qwen/data/prompts.json"
DATASET_FILE   = "/opt/qwen/data/distill_dataset.json"
OUTPUT_DIR     = "/opt/qwen/output"
FINAL_MODEL    = "/opt/qwen/output/final-model"

MAX_NEW_TOKENS = 512
MAX_SEQ_LENGTH = 2048

LORA_R         = 32
LORA_ALPHA     = 64
LORA_DROPOUT   = 0.05
LORA_MODULES   = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"]

EPOCHS         = 3
BATCH_SIZE     = 2
GRAD_ACCUM     = 8
LEARNING_RATE  = 2e-4


# ─────────────────────────────────────────────
# STEP 1 — Load Teacher (32B INT4)
# ─────────────────────────────────────────────

def load_teacher():
    log.info(f"Loading TEACHER: {TEACHER_MODEL} in INT4...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_MODEL,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    vram = torch.cuda.memory_allocated(0) / 1e9
    log.info(f"Teacher loaded. VRAM used: {vram:.1f}GB")
    return model, tokenizer


# ─────────────────────────────────────────────
# STEP 2 — Generate distillation dataset
# Teacher answers all your prompts
# ─────────────────────────────────────────────

def generate_responses(teacher, tokenizer, prompts):
    log.info(f"Generating teacher responses for {len(prompts)} prompts...")
    data = []

    for i, prompt in enumerate(prompts):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(teacher.device)

        with torch.no_grad():
            out = teacher.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        data.append({"prompt": prompt, "response": response})

        if (i + 1) % 50 == 0:
            log.info(f"  {i+1}/{len(prompts)} done")

    os.makedirs("/opt/qwen/data", exist_ok=True)
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    log.info(f"Dataset saved: {DATASET_FILE}")
    return data


# ─────────────────────────────────────────────
# STEP 3 — Load Student (7B FP16 + LoRA)
# ─────────────────────────────────────────────

def load_student():
    log.info(f"Loading STUDENT: {STUDENT_MODEL} in BF16 + LoRA...")
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    log.info("Student loaded")
    return model, tokenizer


# ─────────────────────────────────────────────
# STEP 4 — Train student on teacher responses
# ─────────────────────────────────────────────

def train(student, tokenizer, data):
    log.info(f"Training on {len(data)} examples for {EPOCHS} epochs...")

    def format_example(item):
        messages = [
            {"role": "user",      "content": item["prompt"]},
            {"role": "assistant", "content": item["response"]},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    dataset = Dataset.from_list([format_example(x) for x in data])

    trainer = SFTTrainer(
        model=student,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=OUTPUT_DIR,
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            bf16=True,
            logging_steps=10,
            save_steps=100,
            save_total_limit=2,
            optim="paged_adamw_8bit",
            report_to="none",
            max_seq_length=MAX_SEQ_LENGTH,
            dataset_text_field="text",
        ),
    )

    trainer.train()
    log.info("Training complete")


# ─────────────────────────────────────────────
# STEP 5 — Merge LoRA + save final model
# ─────────────────────────────────────────────

def merge_and_save(student, tokenizer):
    log.info("Merging LoRA into base model...")
    merged = student.merge_and_unload()
    os.makedirs(FINAL_MODEL, exist_ok=True)
    merged.save_pretrained(FINAL_MODEL)
    tokenizer.save_pretrained(FINAL_MODEL)
    log.info(f"Final model saved: {FINAL_MODEL}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # Load prompts
    if not os.path.exists(PROMPTS_FILE):
        log.error(f"Prompts file not found: {PROMPTS_FILE}")
        log.error("Create it at /opt/qwen/data/prompts.json")
        return

    with open(PROMPTS_FILE) as f:
        raw = json.load(f)
    prompts = [x["prompt"] for x in raw]
    log.info(f"Loaded {len(prompts)} prompts")

    # Skip generation if dataset already exists (resume support)
    if os.path.exists(DATASET_FILE):
        log.info(f"Dataset already exists, skipping generation. Delete {DATASET_FILE} to regenerate.")
        with open(DATASET_FILE) as f:
            data = json.load(f)
    else:
        teacher, t_tok = load_teacher()
        data = generate_responses(teacher, t_tok, prompts)
        log.info("Freeing teacher from VRAM...")
        del teacher
        torch.cuda.empty_cache()

    # Train student
    student, s_tok = load_student()
    train(student, s_tok, data)
    merge_and_save(student, s_tok)

    log.info("=" * 50)
    log.info("DISTILLATION COMPLETE!")
    log.info(f"Your model: {FINAL_MODEL}")
    log.info("Next: sudo systemctl start qwen-api")
    log.info("=" * 50)


if __name__ == "__main__":
    main()
