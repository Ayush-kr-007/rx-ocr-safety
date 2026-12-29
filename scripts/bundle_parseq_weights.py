"""Download and bundle baudm/parseq repo + pretrained weights into weights/best_model/."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path


def main() -> None:
    dest = Path("weights/best_model")
    repo_dir = dest / "parseq_repo"
    dest.mkdir(parents=True, exist_ok=True)

    if not repo_dir.exists():
        print("Downloading baudm/parseq repo...")
        data = urllib.request.urlopen(
            "https://github.com/baudm/parseq/archive/refs/heads/main.zip"
        ).read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(dest)
        extracted = dest / "parseq-main"
        if extracted.exists():
            extracted.rename(repo_dir)
        print("Extracted repo to", repo_dir)

    urls: list[str] = []
    pattern = re.compile(r"https://[^\s\"']+parseq[^\s\"']*\.pt")
    for p in repo_dir.rglob("*.py"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        urls.extend(pattern.findall(txt))

    unique_urls = sorted(set(urls))
    print("Found checkpoint URLs:", unique_urls)
    ckpt_url = next(
        (u for u in unique_urls if "parseq-" in u and "tiny" not in u and "patch" not in u),
        unique_urls[0] if unique_urls else None,
    )
    if not ckpt_url:
        raise RuntimeError("Could not find parseq checkpoint URL in repo.")

    ckpt_path = dest / "parseq_state.pt"
    if not ckpt_path.exists():
        print("Downloading checkpoint:", ckpt_url)
        urllib.request.urlretrieve(ckpt_url, ckpt_path)
    print("Bundled checkpoint:", ckpt_path, "size:", ckpt_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
