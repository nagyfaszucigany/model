import filecmp
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path


BIN = Path(sys.argv.pop(1)).absolute()
ROOT = Path(__file__).resolve().parents[2]


def binary(name):
    return str(BIN / ("jaide-" + name))


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class TrainingIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        lines = [text for text in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
                 if text.strip() and not text.startswith(("#", "```"))]
        cls.vocabulary = cls.root / "vocab.bin"
        for name, records in (("train", lines[:-8]), ("validation", lines[-8:])):
            corpus = cls.root / (name + ".jsonl")
            corpus.write_text("".join(json.dumps({"text": text}) + "\n" for text in records),
                              encoding="utf-8")
            if name == "train":
                subprocess.run([binary("vocab-train"), corpus, cls.vocabulary, "512"],
                               check=True, timeout=60)
            subprocess.run([binary("pretokenize"), corpus, cls.root / (name + ".bin"),
                            cls.vocabulary, "32"], check=True, timeout=60)

    def options(self, name, version, resume=None, **options):
        out = self.root / name
        out.mkdir(exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("JAIDE_")}
        env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port()), RANK="0",
                   LOCAL_RANK="0", WORLD_SIZE="1")
        params = dict(MODEL_DIM=16, LAYERS=3, BATCH_SIZE=3, EPOCHS=2, VOCAB_SIZE=512,
                      MAX_SEQ_LEN=32, MAX_SAMPLES=12, TOKENIZER_VOCAB=self.vocabulary,
                      DATASET=self.root / "train.bin", CHECKPOINT_OUTPUT_DIR=out,
                      CHECKPOINT_VERSION=version, CHECKPOINT_INTERVAL_STEPS=3,
                      CHECKPOINT_INTERVAL_EPOCHS=1, SPECTRAL_INTERVAL=2,
                      TARGET_SOURCE_FROZEN=1, SKIP_KNOWLEDGE_GRAPH=1)
        if resume is not None:
            params["RESUME_CHECKPOINT"] = resume
        params.update(options)
        env.update({"JAIDE_" + k: str(v) for k, v in params.items()})
        return env

    def train(self, name, version, resume=None, **options):
        result = subprocess.run([binary("distributed-futhark")],
                                env=self.options(name, version, resume, **options),
                                capture_output=True, timeout=90, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("error(gpa)", result.stderr)
        self.assertNotIn("error(debug_allocator)", result.stderr)
        return result.stderr

    def identical(self, first, second):
        path = Path("epoch_002/model.ckpt")
        self.assertTrue(filecmp.cmp(self.root / first / path, self.root / second / path,
                                    shallow=False))

    def verify_api(self, checkpoint):
        addr = port()
        url = f"http://127.0.0.1:{addr}/v1/"

        def request(route, values=None):
            data = json.dumps(values).encode() if values else None
            req = urllib.request.Request(url + route, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                return json.load(response)

        server = subprocess.Popen([binary("inference-server"), "--model", checkpoint,
                                   "--allow-anonymous", "--host", "127.0.0.1",
                                   "--port", str(addr)], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE)
        try:
            for _ in range(150):
                if server.poll() is not None:
                    self.fail(server.stderr.read().decode())
                try:
                    if request("health")["model_loaded"]:
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                self.fail("Server health timeout")
            prompt = "The reversible scatter flow"
            options = dict(max_tokens=6, return_embeddings=True, top_k=3, temperature=0.2,
                           seed=5, no_repeat_ngram_size=3)
            single = request("inference", dict(text=prompt, **options))
            batch = request("batch_inference", dict(texts=[prompt, prompt], **options))["results"]
            self.assertEqual(len(batch), 2)
            self.assertEqual(len(single["embeddings"]), 16)
            for entry in batch:
                for key in ("tokens", "text", "input_tokens", "embeddings"):
                    self.assertEqual(single[key], entry[key])
            with self.assertRaises(urllib.error.HTTPError) as response:
                request("inference", {"text": prompt, "temperature": 0})
            self.assertEqual(response.exception.code, 400)
        finally:
            server.terminate()
            try:
                server.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.communicate()
                raise

    def test_architectures(self):
        for version in (7, 8, 9, 11):
            with self.subTest(version=version):
                name = str(version)
                self.train(name, version)
                checkpoint = self.root / name / "latest.ckpt"
                self.train(name + "r", version, checkpoint)
                self.identical(name, name + "r")
                self.verify_api(checkpoint)
                result = subprocess.run([binary("evaluate"), checkpoint, self.root / "train.bin",
                                         self.root / "validation.bin"], capture_output=True,
                                        text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                scores = json.loads(result.stdout)
                self.assertGreater(scores["all"]["samples"], 0)
                self.assertLessEqual(scores["all"]["top1"], scores["all"]["top5"])
                self.assertEqual(scores["all"]["samples"], scores["non_whitespace"]["samples"]
                                 + scores["whitespace"]["samples"])

    def test_reject_corruption_and_wrong_architecture(self):
        self.train("base", 8)
        valid = self.root / "base/latest.ckpt"
        data = bytearray(valid.read_bytes())
        data[len(data) // 2] ^= 1
        corrupt = self.root / "corrupt.ckpt"
        corrupt.write_bytes(data)
        for version, path, reason in [(9, valid, "CheckpointVersionMismatch"),
                                      (8, corrupt, "CheckpointCorrupted")]:
            result = subprocess.run([binary("distributed-futhark")],
                                    env=self.options("rejected", version, path), capture_output=True,
                                    text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
        result = subprocess.run([binary("evaluate"), corrupt, self.root / "train.bin",
                                 self.root / "validation.bin"], capture_output=True,
                                text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ChecksumMismatch", result.stderr)

    def test_graph_and_spectral_state(self):
        options = dict(SKIP_KNOWLEDGE_GRAPH=0, CORPUS_PATH=self.root / "train.jsonl",
                       MAX_SAMPLES=0, GRAPH_CHUNK_SIZE=8, REASONING_CYCLES=3,
                       RELATIONAL_PASS_INTERVAL=2, EMBEDDING_SPECTRAL_INTERVAL=2,
                       EMBEDDING_SPECTRAL_TARGET=10, EMBEDDING_LR_SCALE=0.6,
                       EMBEDDING_TRUST_RATIO=0.08, EMBEDDING_DAMPING=1e-6, CHECKPOINT_INTERVAL_STEPS=5)
        log = self.train("graph", 11, **options)
        self.assertIn("relation_hops=", log)
        self.assertIn("embedding_sigma_before=", log)
        checkpoint = self.root / "graph/latest.ckpt"
        self.train("graphr", 11, checkpoint, **options)
        self.identical("graph", "graphr")
        self.verify_api(checkpoint)

    def test_graceful_stop(self):
        self.train("complete", 11)
        proc = subprocess.Popen([binary("distributed-futhark")],
                                env=self.options("stop", 11, CHECKPOINT_INTERVAL_STEPS=0),
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            for line in proc.stderr:
                if "Step 1 start" in line:
                    proc.send_signal(signal.SIGTERM)
                    break
            _, log = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assertEqual(proc.returncode, 0, log)
        checkpoint = self.root / "stop/latest.ckpt"
        self.assertTrue(checkpoint.is_file(), log)
        self.train("continue", 11, checkpoint)
        self.identical("complete", "continue")


if __name__ == "__main__":
    unittest.main()
