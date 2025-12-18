from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)

# -----------------------------
# 1. Load dataset
# -----------------------------
dataset = load_dataset("json", data_files={"train": "data.json"}, field=None)

# -----------------------------
# 2. Load tokenizer and model
# -----------------------------
model_name = "distilgpt2"  # small demo model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# -----------------------------
# 3. Fix padding issue
# -----------------------------
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

# -----------------------------
# 4. Tokenize dataset
# -----------------------------
def tokenize_function(example):
    # Combine instruction and response
    text = f"{example['instruction']}\n{example['response']}"
    return tokenizer(text, truncation=True, max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=False)

# -----------------------------
# 5. Data collator
# -----------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# -----------------------------
# 6. Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./fine_tuned_model",
    save_strategy="steps",
    save_steps=50,
    logging_steps=10,
    learning_rate=2e-5,
    per_device_train_batch_size=1,
    num_train_epochs=1,
    weight_decay=0.01,
    push_to_hub=False,
)

# -----------------------------
# 7. Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# -----------------------------
# 8. Start fine-tuning
# -----------------------------
trainer.train()

# -----------------------------
# 9. Save model
# -----------------------------
trainer.save_model("./fine_tuned_model")
print("Fine-tuning complete! Model saved to ./fine_tuned_model")
