import torch
import csv
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from textattack.attack_recipes import TextFoolerJin2019
from textattack.models.wrappers import HuggingFaceModelWrapper
from run_glue_blake2_with_collator_fixed_768_embed import TokenIDManager, CustomBertWithDynamicEmbed
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import os

# === CONFIGURATION ===
MODEL_PATH = "C:/Users/Moses/Desktop/MIS 760/Project/sentinellm-aaai2024-main/results/pytorch_model.bin"
OUTPUT_DIR = "results"
LOG_DIR = "runs/adversarial_eval"
KEY = "languagemodel123"
MAX_LEN = 128
VOCAB_SIZE = 50000
EMBED_DIM = 768
NUM_SAMPLES = 20

os.makedirs(OUTPUT_DIR, exist_ok=True)
writer = SummaryWriter(log_dir=LOG_DIR)

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
base_model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
model = CustomBertWithDynamicEmbed(base_model, embedding_dim=EMBED_DIM, vocab_size=VOCAB_SIZE)
state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
model.load_state_dict(state_dict, strict=False)
model.eval()

manager = TokenIDManager()

def tokenize_and_encrypt(text):
    tokens = tokenizer.tokenize(text)
    token_ids = [manager.get_token_id(tok, KEY) for tok in tokens]
    token_ids = token_ids[:MAX_LEN] + [0] * max(0, MAX_LEN - len(token_ids))
    attention_mask = [1] * min(len(tokens), MAX_LEN) + [0] * max(0, MAX_LEN - len(tokens))
    return torch.tensor([token_ids]), torch.tensor([attention_mask])

def encrypt_and_embed(token_ids):
    return model.dynamic_embed(token_ids)

def generate_adversarial_example(text, label):
    victim_model = AutoModelForSequenceClassification.from_pretrained("textattack/bert-base-uncased-SST-2")
    victim_tokenizer = AutoTokenizer.from_pretrained("textattack/bert-base-uncased-SST-2")
    wrapper = HuggingFaceModelWrapper(victim_model, victim_tokenizer)
    attack = TextFoolerJin2019.build(wrapper)
    result = attack.attack(text, label)
    return result.perturbed_text()

def run():
    dataset = load_dataset("glue", "sst2", split="validation")
    with open(os.path.join(OUTPUT_DIR, "adversarial_eval.csv"), "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["Index", "Original", "Adversarial", "TrueLabel", "OrigPred", "AdvPred", "Drift"])

        for idx in range(NUM_SAMPLES):
            original_text = dataset[idx]["sentence"]
            label = dataset[idx]["label"]
            try:
                adversarial_text = generate_adversarial_example(original_text, label)
            except Exception as e:
                print(f"[!] Skipped {idx} due to attack error: {e}")
                continue

            # Encrypt + embed original
            orig_ids, orig_mask = tokenize_and_encrypt(original_text)
            adv_ids, adv_mask = tokenize_and_encrypt(adversarial_text)

            orig_embed = encrypt_and_embed(orig_ids)
            adv_embed = encrypt_and_embed(adv_ids)

            with torch.no_grad():
                orig_logits = model(encrypted_token_ids=orig_ids, attention_mask=orig_mask).logits
                adv_logits = model(encrypted_token_ids=adv_ids, attention_mask=adv_mask).logits

            orig_pred = torch.argmax(orig_logits).item()
            adv_pred = torch.argmax(adv_logits).item()

            drift_score = F.cosine_similarity(orig_embed, adv_embed, dim=-1).mean().item()

            print(f"[{idx}] Drift: {drift_score:.4f} | True: {label} | Orig: {orig_pred} | Adv: {adv_pred}")
            writer.add_scalar("Drift/Score", drift_score, idx)
            writer.add_scalar("Prediction/Original", orig_pred, idx)
            writer.add_scalar("Prediction/Adversarial", adv_pred, idx)

            writer_csv.writerow([idx, original_text, adversarial_text, label, orig_pred, adv_pred, drift_score])

    print(f"\n✅ Done. Results saved to {os.path.join(OUTPUT_DIR, 'adversarial_eval.csv')} and logged to TensorBoard.")

if __name__ == "__main__":
    run()
