# Downloads wikitext-2-raw from llama.cpp's official mirror (the same corpus llama-perplexity
# uses) and writes plain-text slices for the KLD runs.
# usage: python make_corpus.py [out_dir]   (default: the current directory)
import sys, urllib.request, zipfile, io, os

URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    data = urllib.request.urlopen(URL).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(out)
    text = open(os.path.join(out, "wikitext-2-raw", "wiki.test.raw"), encoding="utf-8").read()
    # skip the leading heading; the 2026-12-15 runs used 4000-char slices from this offset
    i = text.find("Robert Boulter is")
    for chars in (4000, 6000):
        open(os.path.join(out, f"corpus_{chars}.txt"), "w", encoding="utf-8").write(text[i:i + chars])
    print(f"wrote {out}/wikitext-2-raw/ and corpus_4000.txt / corpus_6000.txt (from wiki.test.raw)")

if __name__ == "__main__":
    main()
