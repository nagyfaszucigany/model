import json
import os
import subprocess
import sys
from pathlib import Path


def main(vocab):
    binary = Path(os.getenv("JAIDE_BIN_DIR", "zig-out/bin")) / "jaide-dialogue"
    tokens = [bytes.fromhex(t) for t in (vocab.parent / "tokens.hex").read_text().splitlines()]
    queries = [
        {"question": "What causes erosion?", "facts": "Water causes erosion."},
        {"question": "What causes erosion?"},
        {"question": "Water causes erosion. What causes erosion?"},
        {
            "question": "What causes erosion?",
            "facts": "Water causes erosion. erosion causes damage.",
        },
        {"question": "What contains Budapest?", "facts": "Hungary contains Budapest."},
    ]
    payload = "".join(json.dumps(q) + "\n" for q in queries)
    result = subprocess.run(
        [binary, vocab, "knowledge"], text=True, input=payload, capture_output=True, check=True
    )
    records = [json.loads(s) for s in result.stdout.splitlines()]
    if len(records) != len(queries):
        raise ValueError("Missing query response")
    for record, expected in zip(records, ["Water", None, "Water", "Water", "Hungary"]):
        if expected is None:
            if record["relations"] or record["hints"] or record["links"]:
                raise ValueError("Previous request leaked")
            continue
        direct = [h for h in record["hints"] if h["direct"]]
        answers = [b"".join(tokens[i] for i in h["ids"]).decode().strip() for h in direct]
        if answers != [expected] or record["iterations"] <= 0 or not record["links"]:
            raise ValueError((expected, record))
    print("Passed graph projection, ESSO, isolated requests, inline context and edge direction")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
