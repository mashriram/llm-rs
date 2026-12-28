"""Checks what a program does with a real model on this machine's device:
guessing ahead, a small model that writes ahead, and answers in a fixed form.

    python scripts/check_answers.py target/release/llm MODEL.gguf [--draft SMALL.gguf]

Without --draft the model writes ahead of itself, so nearly all of it is right.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

LINES = "\n".join(f"{n}: {animal}" for n, animal in enumerate(
    "cat dog horse cow sheep goat pig duck goose hen fox wolf bear deer hare".split(), 1))
COPY = f"Copy this list exactly:\n{LINES}\n\nCopy:\n{LINES}\n\nCopy:\n"
STORY = "Tell a short story about a bicycle."


class Server:
    def __init__(self, llm, model, *options, guesses=16):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = open("check_answers.log", "a+")
        env = {**os.environ, "LLM_GUESS_TOKENS": str(guesses)}
        self.process = subprocess.Popen([llm, "serve", model, "--port", str(self.port), *options], env=env, stdout=self.log, stderr=self.log)

    def __enter__(self):
        for _ in range(1200):
            if self.process.poll() is not None:
                break
            try:
                self.get("/health")
                return self
            except OSError:
                time.sleep(0.1)
        self.__exit__()
        sys.exit("the server did not start: see check_answers.log")

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()

    def get(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data, {"content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as r:
            return r.read().decode()

    def ask(self, prompt, tokens, **options):
        body = {"model": "", "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0, **options}
        return json.loads(self.get("/v1/chat/completions", body))["choices"][0]["message"]["content"]

    def metrics(self):
        return {k: float(v) for k, v in re.findall(r"^(llm_\S+) ([\d.]+)$", self.get("/metrics"), re.M)}


def same(name, got, want):
    """Tokens checked together are rounded a little differently from one at a
    time, so a close call may go the other way; most of a text has none."""
    n = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    print(f"  {name}: {'same' if got == want else f'the same for {n} of {len(want)} characters'}")
    return n >= min(len(want), 40)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("llm")
    p.add_argument("model")
    p.add_argument("--draft")
    a = p.parse_args()
    wrong = []

    def check(what, ok):
        print(("ok    " if ok else "WRONG ") + what, flush=True)
        if not ok:
            wrong.append(what)

    with Server(a.llm, a.model, guesses=0) as s:
        copy, story = s.ask(COPY, 90), s.ask(STORY, 60)
        check("nothing is guessed when that is off", s.metrics()["llm_guessed_tokens_total"] == 0)
    print(f"  {copy[:60]!r}\n  {story[:60]!r}")

    with Server(a.llm, a.model) as s:
        check("guessing keeps the answers", all([same("copy", s.ask(COPY, 90), copy), same("story", s.ask(STORY, 60), story)]))
        m = s.metrics()
        print(f"  {m['llm_guessed_tokens_right_total']:.0f} of {m['llm_guessed_tokens_total']:.0f} guesses right")

        schema = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 20}, "age": {"type": "integer", "minimum": 0, "maximum": 120}},
                  "required": ["name", "age"], "additionalProperties": False}
        text = s.ask("Describe a person as JSON.", 80, response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema}})
        try:
            person = json.loads(text)
        except ValueError:
            person = {}
        check(f"a JSON Schema is kept: {text!r}", set(person) == {"name", "age"} and type(person["age"]) is int and 0 <= person["age"] <= 120)
        text = s.ask("Is the sky blue?", 10, guided_choice=["maybe", "certainly"])
        check(f"one of the choices is said: {text!r}", text in ("maybe", "certainly"))
        text = s.ask("Name a date.", 20, guided_regex=r"\d{4}-\d{2}-\d{2}")
        check(f"a regular expression is kept: {text!r}", re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) is not None)

    with Server(a.llm, a.model, "--draft", a.draft or a.model) as s:
        check("a small model keeps the answers", all([same("copy", s.ask(COPY, 90), copy), same("story", s.ask(STORY, 60), story)]))
        m = s.metrics()
        print(f"  {m['llm_guessed_tokens_right_total']:.0f} of {m['llm_guessed_tokens_total']:.0f} guesses right;",
              ", ".join(f"{k[len('llm_steps_total{guesses='):-1]} {v:.0f}" for k, v in m.items() if k.startswith("llm_steps_total")))
    if wrong:
        sys.exit(f"{len(wrong)} wrong")


main()
