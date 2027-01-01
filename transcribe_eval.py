"""Transcribe the code-switched dataset with NGO ASR v2 and score WER, CER, SER.

pip install torch transformers soundfile pandas openpyxl jiwer huggingface_hub
"""
import re
import sys
import unicodedata
from pathlib import Path

import jiwer
import pandas as pd

REPO = "DOAIxILPRL-KU/nepali-english-codeswitched"
MODEL = "nepalgetonline/ngo-nepali-asr-v2"
DATA_DIR = r"D:\NTC ASR\nepali-english-codeswitched"
SPLIT = "validation"     # "validation", "eval" or "train"
LIMIT = None             # set to 5 for a quick test

SPLITS = {"eval": ("metadata_cycle2.csv", "eval_audios"),
          "train": ("metadata_cycle1.csv", "audios"),
          "validation": (str(Path("metadata_validation.csv").resolve()), "audios")}
BATCH = 8                # lower to 4 or 1 if the GPU runs out of memory
PRED_FILE = Path(f"predictions_{SPLIT}.csv")
MAP_FILE = Path("english_words.csv")
OUT_FILE = Path(f"results_{SPLIT}.xlsx")


def data_dir():
    if DATA_DIR:
        return Path(DATA_DIR)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO, repo_type="dataset", local_files_only=True))


def transcribe(df, audio_dir):
    done = {}
    if PRED_FILE.exists():
        old = pd.read_csv(PRED_FILE, encoding="utf-8-sig").fillna("")
        done = dict(zip(old.file_name, old.prediction))
    todo = [n for n in df.file_name if n not in done]
    if not todo:
        return done

    import soundfile as sf
    import torch
    from transformers import pipeline

    gpu = torch.cuda.is_available() and "--cpu" not in sys.argv
    print("Loading model on", "GPU" if gpu else "CPU")
    asr = pipeline("automatic-speech-recognition", model=MODEL,
                   device="cuda:0" if gpu else "cpu",
                   dtype=torch.float16 if gpu else torch.float32)

    for start in range(0, len(todo), BATCH):
        names, inputs = [], []
        for name in todo[start:start + BATCH]:
            try:
                audio, sr = sf.read(audio_dir / Path(name).name,
                                    dtype="float32", always_2d=True)
            except Exception as e:
                print("skipped", name, e)
                continue
            names.append(name)
            inputs.append({"raw": audio.mean(axis=1), "sampling_rate": sr})
        if not names:
            continue

        # clips over 30 s have longer features and cannot share a batch
        kwargs = {"language": "ne", "task": "transcribe"}
        short = [i for i, x in enumerate(inputs)
                 if len(x["raw"]) <= 30 * x["sampling_rate"]]
        results = [None] * len(inputs)
        if short:
            outputs = asr([dict(inputs[i]) for i in short],
                          batch_size=BATCH if gpu else 1,
                          generate_kwargs=kwargs)
            for i, out in zip(short, outputs):
                results[i] = out
        for i in range(len(inputs)):
            if results[i] is None:             # long clip, on its own
                results[i] = asr(dict(inputs[i]), return_timestamps=True,
                                 generate_kwargs=kwargs)

        for name, out in zip(names, results):
            done[name] = out["text"].strip()
        # saved after every batch, so an interrupted run can resume
        pd.DataFrame({"file_name": list(done), "prediction": list(done.values())}
                     ).to_csv(PRED_FILE, index=False, encoding="utf-8-sig")
        print(f"{min(start + BATCH, len(todo))}/{len(todo)} done")
    return done


DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def clean(text):
    text = unicodedata.normalize("NFC", str(text)).lower().translate(DIGITS)
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def english_map(references):
    """Keep english_words.csv up to date and return the filled-in spellings."""
    words = sorted({w for r in references for w in re.findall(r"[a-z]+", r)})
    known = {}
    if MAP_FILE.exists():
        old = pd.read_csv(MAP_FILE, encoding="utf-8-sig", dtype=str).fillna("")
        known = dict(zip(old.english, old.devanagari))
    for w in words:
        known.setdefault(w, "")
    pd.DataFrame({"english": list(known), "devanagari": list(known.values())}
                 ).to_csv(MAP_FILE, index=False, encoding="utf-8-sig")
    return {k: v.strip() for k, v in known.items() if str(v).strip()}, words


def to_devanagari(text, mapping):
    return re.sub(r"[a-z]+", lambda m: mapping.get(m.group(), m.group()), text)


def scores(refs, hyps):
    return {"WER %": 100 * jiwer.wer(refs, hyps),
            "CER %": 100 * jiwer.cer(refs, hyps),
            "SER %": 100 * sum(r != h for r, h in zip(refs, hyps)) / len(refs)}


def report(df, predictions):
    df = df.copy()
    df = df[df.file_name.isin(predictions)].copy()
    df["prediction"] = [predictions[n] for n in df.file_name]
    refs = [clean(t) for t in df.transcription]
    hyps = [clean(t) for t in df.prediction]

    keep = [i for i, r in enumerate(refs) if r]     # jiwer needs a reference
    df, refs, hyps = df.iloc[keep], [refs[i] for i in keep], [hyps[i] for i in keep]

    mapping, words = english_map(refs)
    adjusted = [to_devanagari(r, mapping) for r in refs]
    hyps_adj = [to_devanagari(h, mapping) for h in hyps]

    df["reference_devanagari"] = adjusted
    df["WER %"] = [100 * jiwer.wer(r, h) for r, h in zip(adjusted, hyps_adj)]
    df["CER %"] = [100 * jiwer.cer(r, h) for r, h in zip(adjusted, hyps_adj)]
    df["sentence_error"] = [int(r != h) for r, h in zip(adjusted, hyps_adj)]

    summary = pd.DataFrame([
        {"scoring": "Raw reference (English in Latin)", **scores(refs, hyps)},
        {"scoring": "English mapped to Devanagari", **scores(adjusted, hyps_adj)},
    ])
    summary["clips"] = len(df)
    summary["English words mapped"] = f"{sum(w in mapping for w in words)}/{len(words)}"

    with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as xl:
        summary.round(2).to_excel(xl, sheet_name="Summary", index=False)
        df.round(2).to_excel(xl, sheet_name="Results", index=False)
        for sheet in xl.sheets.values():
            sheet.freeze_panes = "B2"
            for col in "ABCD":
                sheet.column_dimensions[col].width = 45

    print(summary.round(2).to_string(index=False))
    print("Saved", OUT_FILE.resolve())


def main():
    root = data_dir()
    meta, folder = SPLITS[SPLIT]
    df = pd.read_csv(root / meta, encoding="utf-8-sig")[["file_name", "transcription"]]
    if LIMIT:
        df = df.head(LIMIT)
    report(df, transcribe(df, root / folder))


if __name__ == "__main__":
    main()