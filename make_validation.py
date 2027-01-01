"""Build a Devanagari-only validation set from the human transcripts.

Ollama only converts the English (Latin) words; the Nepali text is unchanged.
"""
import csv
import json
import random
import re
import urllib.error
import urllib.request
from pathlib import Path

from transcribe_eval import data_dir

MODEL = "gemma4:e4b"
SOURCE = "metadata_cycle1.csv"        # the 10,000-clip file
CLIPS = None                          # None = every transcript
CPU_ONLY = True                       # False if Ollama works on your GPU
OUT = Path("metadata_validation.csv")
MAP_FILE = Path("english_words.csv")
LATIN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
DEVANAGARI = re.compile(r"^[\u0900-\u097F\u200c\u200d ]+$")


def ask(words):
    prompt = ("Write each English word in Nepali Devanagari script as it is "
              "pronounced. Do not translate. Spell short forms letter by letter "
              "when they are spoken that way (AI = एआई). Reply with one JSON "
              "object whose keys are exactly these words: "
              + json.dumps(words))
    body = {"model": MODEL, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, **({"num_gpu": 0} if CPU_ONLY else {})},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        reply = json.loads(json.load(r)["message"]["content"])
    return {k.lower(): v.strip() for k, v in reply.items()
            if isinstance(v, str) and DEVANAGARI.match(v.strip())}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_map(mapping):
    with MAP_FILE.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["english", "devanagari"])
        w.writerows(sorted(mapping.items()))


def main():
    rows = [r for r in read_rows(data_dir() / SOURCE)
            if r["transcription"].strip()]
    random.seed(42)
    picked = random.sample(rows, CLIPS) if CLIPS else rows
    print(f"{len(picked)} transcripts from {SOURCE}")

    mapping = {}
    if MAP_FILE.exists():
        mapping = {r["english"]: (r["devanagari"] or "").strip()
                   for r in read_rows(MAP_FILE)}

    words = sorted({w.lower() for r in picked
                    for w in LATIN.findall(r["transcription"])})
    for attempt in (30, 5):                      # retry leftovers in small groups
        todo = [w for w in words if not mapping.get(w)]
        for i in range(0, len(todo), attempt):
            batch = todo[i:i + attempt]
            try:
                answer = ask(batch)
            except json.JSONDecodeError:
                continue
            except urllib.error.HTTPError as e:
                raise SystemExit("Ollama error: " + e.read().decode())
            mapping.update({w: answer[w] for w in batch if w in answer})
            save_map(mapping)
            print(f"converted {min(i + attempt, len(todo))}/{len(todo)} words")

    if OUT.exists():
        backup = OUT.with_suffix(".old.csv")
        OUT.replace(backup)
        print("Previous file kept as", backup)

    kept = skipped = 0
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "transcription", "original"])
        for r in picked:
            original = r["transcription"]
            text = LATIN.sub(lambda m: mapping.get(m.group().lower()) or m.group(),
                             original)
            if LATIN.search(text):
                skipped += 1                     # keep the set fully Devanagari
                continue
            w.writerow([r["file_name"], text, original])
            kept += 1

    save_map(mapping)
    print(f"Saved {kept} clips to {OUT}; skipped {skipped} with unconverted words")


if __name__ == "__main__":
    main()