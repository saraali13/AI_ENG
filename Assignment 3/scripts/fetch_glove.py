"""Download the offline GloVe vectors used by EMBED_BACKEND=glove (69 MB)."""
import sys, urllib.request
from pathlib import Path

URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache" / "kettle" / "glove-wiki-gigaword-50.gz"
dest.parent.mkdir(parents=True, exist_ok=True)
if dest.exists():
    print(f"already there: {dest}")
else:
    print(f"downloading to {dest} ...")
    urllib.request.urlretrieve(URL, dest)
    print("done")
