# Pull the Plug

One language model, split over several laptops. Unplug one in the middle of an answer, and the sentence still finishes with exactly the same words.

Work in progress: measurements and pictures are on their way.

```
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-0.5B-Instruct', local_dir='model')"
python -m plug.demo
```

How it works: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
