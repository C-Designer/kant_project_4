"""고정한 Qwen 토크나이저와 채팅 템플릿으로 입력 길이를 센다."""
import hashlib
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

TOKENIZER_DIR = Path("outputs/qwen-tokenizer")
TOKENIZER_SHA256 = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "5f95699c6cf42ee1e3ea6c468d6a1ad61fef4aadf5802b1b56fddbf68370a192",
}


class ServiceTokenizer:
    def __init__(self):
        directory = TOKENIZER_DIR
        for file, expected in TOKENIZER_SHA256.items():
            if hashlib.sha256((directory / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected {file}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        template = json.loads((directory / "tokenizer_config.json").read_text())["chat_template"]
        self.chat = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template)

    def length(self, messages):
        rendered = self.chat.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        return len(self.tokenizer.encode(rendered, add_special_tokens=False).ids)
