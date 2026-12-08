import json
import math
import urllib.request

from src.prompt import LETTERS


class LlamaServerClient:
    def __init__(self, url="http://127.0.0.1:8080", n_probs=50, timeout=300):
        self.url = url.rstrip("/") + "/completion"
        self.n_probs = n_probs
        self.timeout = timeout

    def score(self, prompt, n_options):
        payload = {
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": self.n_probs,
            "temperature": 0,
            "cache_prompt": False,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.loads(response.read().decode("utf-8"))
        return parse_reply(reply, n_options)


def parse_reply(reply, n_options):
    letters = LETTERS[:n_options]
    raw = {letter: 0.0 for letter in letters}
    for candidate in reply["completion_probabilities"][0]["top_logprobs"]:
        token = candidate["token"].strip()
        if token in raw:
            raw[token] += math.exp(candidate["logprob"])

    mass = sum(raw.values())
    if mass > 0:
        probs = [raw[letter] / mass for letter in letters]
    else:
        probs = [1.0 / n_options] * n_options

    timings = reply["timings"]
    return {
        "probs": probs,
        "pred": letters[max(range(n_options), key=lambda i: probs[i])],
        "letter_mass": mass,
        "letters_found": sum(1 for value in raw.values() if value > 0),
        "n_prompt_tokens": timings["prompt_n"],
        "prompt_ms": timings["prompt_ms"],
        "gen_ms": timings["predicted_ms"],
        "ttft_ms": timings["prompt_ms"] + timings["predicted_ms"],
    }
