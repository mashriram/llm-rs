"""Writes docs/command-line.md from the program's own help.

    python scripts/gen_cli_docs.py target/release/llm
"""

import re
import subprocess
import sys
from pathlib import Path

INTRO = """# Command line

`llm COMMAND --help` prints the same. `MODEL` is a name from `llm list`, or the path
of a GGUF file or a Hugging Face folder.

<!-- Made by scripts/gen_cli_docs.py: change the program's help, not this file. -->
"""


def help_of(program, *command):
    return subprocess.run([program, *command, "--help"], check=True, capture_output=True, text=True).stdout


def section(text, name):
    m = re.search(rf"^{name}:\n(.*?)(?=^\S|\Z)", text, re.S | re.M)
    return m.group(1) if m else ""


def entries(block):
    """`(what is typed, explanation)` of an indented list."""
    out = []
    for line in block.splitlines():
        if not line.strip():
            continue
        # An entry begins at most 6 spaces in; its explanation follows it or
        # stands below, further in.
        if re.match(r" {2,6}\S", line):
            head, _, rest = line.strip().partition("  ")
            out.append([head, rest.strip()])
        elif out:
            out[-1][1] = f"{out[-1][1]} {line.strip()}".strip()
    return [(h, t) for h, t in out if "--help" not in h and "--version" not in h and h.split()[0] != "help"]


def table(title, rows):
    if not rows:
        return ""
    # A bar would end the cell, and an angle bracket start a tag.
    clean = lambda s: s.replace("|", "\\|")
    text = lambda s: clean(re.sub(r"`[^`]*`|[<>]", lambda m: m[0] if m[0][0] == "`" else {"<": "&lt;", ">": "&gt;"}[m[0]], s))
    return f"\n| {title} | |\n|---|---|\n" + "".join(f"| `{clean(h)}` | {text(t)} |\n" for h, t in rows)


def describe(program, *command):
    text = help_of(program, *command)
    about = text.split("\n\n")[0].strip()
    usage = re.search(r"^Usage: \S+ (.*)$", text, re.M).group(1)
    out = f"\n## llm {' '.join(command)}\n\n{about}.\n\n```\nllm {usage}\n```\n"
    subs = entries(section(text, "Commands"))
    out += table("Command", subs) + table("Argument", [e for e in entries(section(text, "Arguments")) if e[1]])
    out += table("Option", entries(section(text, "Options")))
    return out + "".join(describe(program, *command, name) for name, _ in subs)


def main():
    program = sys.argv[1]
    names = [name for name, _ in entries(section(help_of(program), "Commands"))]
    page = INTRO + "".join(describe(program, name) for name in names)
    Path(__file__).parent.parent.joinpath("docs/command-line.md").write_text(page)


main()
