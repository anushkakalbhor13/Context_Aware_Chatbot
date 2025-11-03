import os
from typing import Optional
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.memory.memory import ConversationMemoryBuffer
from src.utils.constants import USER_TOKEN, ASSISTANT_TOKEN, EOT_TOKEN, SPECIAL_TOKENS, PAD_TOKEN
from src.utils.formatting import format_prompt_for_assistant


def _ensure_special_tokens(tokenizer: AutoTokenizer) -> AutoTokenizer:
    special = {"additional_special_tokens": [t for t in SPECIAL_TOKENS if t not in tokenizer.get_vocab()], "pad_token": PAD_TOKEN}
    tokenizer.add_special_tokens(special)
    return tokenizer


def _postprocess(text: str) -> str:
    # Remove any lingering special tokens and collapse whitespace
    for tok in SPECIAL_TOKENS + [USER_TOKEN, ASSISTANT_TOKEN]:
        text = text.replace(tok, " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


class Chatbot:
    def __init__(self, model_path: str, tokenizer_path: Optional[str] = None, device: Optional[str] = None):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
        self.tokenizer = _ensure_special_tokens(self.tokenizer)
        self.model = AutoModelForCausalLM.from_pretrained(model_path)
        # Resize in case new tokens were added
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def generate(self, memory: ConversationMemoryBuffer, user_message: str, **gen_kwargs) -> str:
        memory.add_user(user_message)
        prompt = format_prompt_for_assistant(memory.get_messages())
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        eos_id = self.tokenizer.convert_tokens_to_ids(EOT_TOKEN)
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        defaults = dict(
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.92,
            do_sample=True,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        defaults.update(gen_kwargs)
        output = self.model.generate(**inputs, **defaults)
        # Decode only newly generated span
        full = self.tokenizer.decode(output[0], skip_special_tokens=False)
        gen = full[len(prompt):] if full.startswith(prompt) else full
        # Trim at EOT and clean
        eot_idx = gen.find(EOT_TOKEN)
        if eot_idx != -1:
            gen = gen[:eot_idx]
        reply = self.tokenizer.decode(self.tokenizer(gen, return_tensors=None)["input_ids"], skip_special_tokens=True) if gen else gen
        reply = _postprocess(reply)
        if not reply:
            reply = "Sure—how can I help?"
        memory.add_assistant(reply)
        return reply
