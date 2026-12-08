LETTERS = "ABCDEFGH"

SYSTEM_PROMPTS = {
    "qwen2.5": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
}


def format_question(question, options, context=None):
    lines = []
    if context:
        lines.append(f"Passage: {context.strip()}")
    lines.append(f"Question: {question.strip()}")
    for letter, option in zip(LETTERS, options):
        lines.append(f"{letter}. {option.strip()}")
    lines.append("Answer with the letter only.")
    return "\n".join(lines)


def build_prompt(family, question, options, context=None):
    user = format_question(question, options, context)
    if family == "qwen2.5":
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPTS[family]}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    raise ValueError(f"unknown model family: {family}")
