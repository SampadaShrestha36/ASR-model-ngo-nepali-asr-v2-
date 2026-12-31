from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="DOAIxILPRL-KU/nepali-english-codeswitched",
    repo_type="dataset",
    local_dir="../nepali-english-codeswitched",
    allow_patterns=["audios/*", "eval_audios/*", "*.csv"]
)

print("Download complete!")