import math
import os
import re
import sys

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or",
    "in", "on", "for", "my", "i", "me", "you", "your", "we", "our",
    "it", "this", "that", "do", "does", "what", "how", "can", "with",
    "be", "if", "at", "by", "from",
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def load_chunks(docs_dir="docs"):
    chunks = []
    for fname in sorted(os.listdir(docs_dir)):
        if not fname.endswith(".md"):
            continue
        path = os.path.join(docs_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        blocks = re.split(r"\n\s*\n", text)
        num = 0
        for blk in blocks:
            b = blk.strip()
            if not b or b.startswith("#"):
                continue
            num += 1
            chunks.append({"id": f"{fname}#{num}", "source": fname, "text": b})
    return chunks


# AI-assisted (Gemini), checked by me
class PolicySearch:
    def __init__(self, docs_dir="docs"):
        self.chunks = load_chunks(docs_dir)
        self.tokenized = [tokenize(c["text"]) for c in self.chunks]
        self.N = len(self.chunks)
        self.avgdl = (sum(len(t) for t in self.tokenized) / self.N) if self.N else 0.0
        self.df = {}
        for words in self.tokenized:
            for w in set(words):
                self.df[w] = self.df.get(w, 0) + 1

    def search(self, query, k=3):
        if not self.chunks or self.avgdl == 0:
            return []
        q_words = set(tokenize(query))
        if not q_words:
            return []
        k1, b = 1.5, 0.75
        scored = []
        for idx, chunk in enumerate(self.chunks):
            words = self.tokenized[idx]
            dl = len(words)
            if dl == 0:
                continue
            score = 0.0
            for w in q_words:
                tf = words.count(w)
                if tf == 0:
                    continue
                df = self.df.get(w, 0)
                idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / self.avgdl))
            if score > 0:
                scored.append({
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "text": chunk["text"],
                    "score": round(score, 3),
                })
        scored.sort(key=lambda x: (-x["score"], x["id"]))
        return scored[:k]


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: python rag.py \"<question>\"", file=sys.stderr)
        return 1
    query = " ".join(args)
    results = PolicySearch().search(query)
    for r in results:
        print(f"{r['score']:.3f} {r['id']} {r['text'][:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
