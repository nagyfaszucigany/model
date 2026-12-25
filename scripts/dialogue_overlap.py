import hashlib
import json
from pathlib import Path

import modal

app = modal.App("jaide-dialogue-overlap")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
image = modal.Image.debian_slim(python_version="3.11").pip_install("pyahocorasick==2.1.0")
base = Path("/data/dense-dialogue")


@app.function(image=image, volumes={"/data": volume}, cpu=2, memory=4096, timeout=600)
def audit(questions: list[str]):
    import shutil
    import unicodedata

    import ahocorasick

    def normalized(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    with (base / "test.jsonl").open() as stream:
        test = [json.loads(line) for line in stream]
    prompts = {normalized(row["question"]) for row in test}
    answers = {normalized(row["answer"]) for row in test}
    machine = ahocorasick.Automaton()
    for idx, question in enumerate(questions):
        key = normalized(question)
        machine.add_word(key, machine.get(key, ()) + (idx,))
    machine.make_automaton()
    found = set()
    seen_prompts = set()
    seen_answers = set()
    pairs = 0
    local = Path("/root/train.jsonl")
    shutil.copyfile(base / local.name, local)
    with local.open() as stream:
        for line in stream:
            pair = json.loads(line)
            q, a = normalized(pair["question"]), normalized(pair["answer"])
            pairs += 1
            if q in prompts:
                seen_prompts.add(q)
            if a in answers:
                seen_answers.add(a)
            for field in (q, a):
                for _, indexes in machine.iter(field):
                    found.update(indexes)
    return {
        "train_pairs": pairs,
        "test_pairs": len(test),
        "test_question_matches": sum(normalized(r["question"]) in seen_prompts for r in test),
        "test_answer_matches": sum(normalized(r["answer"]) in seen_answers for r in test),
        "test_matches": [
            i
            for i, row in enumerate(test)
            if normalized(row["question"]) in seen_prompts
            or normalized(row["answer"]) in seen_answers
        ],
        "commonsense_questions": len(questions),
        "commonsense_substring_matches": sorted(found),
        "normalization": "Unicode NFKC, casefold, whitespace collapsed",
    }


@app.local_entrypoint()
def main(folder: str = "results"):
    import pyarrow.parquet as pq

    path = Path(folder) / "csqa.parquet"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660":
        raise ValueError("Unexpected validation set")
    result = audit.remote(pq.read_table(path, columns=["question"])["question"].to_pylist())
    text = json.dumps(result, indent=2)
    (Path(folder) / "overlap.json").write_text(text + "\n")
    print(text)
