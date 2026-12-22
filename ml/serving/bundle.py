"""Runtime ML serving bundle for live BookVerse FastAPI inference.

Loads ONLY trained versioned artifacts (zero retraining on startup!):
- Active model manifest
- Best item mapper (Ridge or PyTorch MLP) + embedding encoder (TF-IDF/SVD, Word2Vec, or MiniLM)
- Best user mapper (Ridge or PyTorch MLP) + genre preference vocabulary
- Regularized least-squares fold-in helper
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from ml.config import resolve_path
from ml.mappings.mlp_model import FactorMapperMLP, predict_mlp
from ml.mappings.user_features import build_single_user_feature
from ml.nlp.text_prep import build_book_document, tokenize_for_traditional


class ServingBundle:
    def __init__(self, manifest_path: Path | None = None):
        mp = manifest_path or resolve_path("artifacts/manifests/active_manifest.json")
        if not mp.exists():
            raise FileNotFoundError(
                f"Active model manifest not found at {mp}. Run the ML pipeline first."
            )
        self.manifest: dict[str, Any] = json.loads(mp.read_text(encoding="utf-8"))
        self.model_version: str = self.manifest["model_version"]
        self.rank: int = int(self.manifest["rank"])
        self.art_dir: Path = Path(self.manifest["artifacts_dir"])
        self.emb_dir: Path = self.art_dir / "embeddings"
        self.map_dir: Path = self.art_dir / "mappings"

        self.item_emb_name: str = self.manifest["item_embedding_name"]
        self.item_mapper_type: str = self.manifest["item_mapper_type"]
        self.user_emb_name: str = self.manifest["user_embedding_name"]
        self.user_mapper_type: str = self.manifest["user_mapper_type"]

        vocab = json.loads((self.emb_dir / "preference_vocab.json").read_text(encoding="utf-8"))
        self.genres: list[str] = vocab["genres"]
        self.genre_to_idx: dict[str, int] = {g: i for i, g in enumerate(self.genres)}

        self._item_mapper_fn = self._load_mapper("item", self.item_mapper_type)
        self._user_mapper_fn = self._load_mapper("user", self.user_mapper_type)

        # Lazy-loaded encoders for live text embedding (MiniLM / TF-IDF / Word2Vec)
        self._minilm = None
        self._tfidf_vec = None
        self._tfidf_svd = None
        self._w2v_model = None
        self._w2v_idf = None

    def _load_mapper(self, role: str, kind: str):
        prefix = "best_item_mapper" if role == "item" else "best_user_mapper"
        if kind == "ridge":
            blob = joblib.load(self.map_dir / f"{prefix}.joblib")
            return lambda X: blob["model"].predict(blob["scaler"].transform(X)).astype(np.float32)
        ckpt = torch.load(self.map_dir / f"{prefix}.pt", map_location="cpu", weights_only=False)
        model = FactorMapperMLP(ckpt["input_dim"], ckpt["output_dim"], ckpt["hidden_dims"], ckpt["dropout"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return lambda X: predict_mlp(model, X, ckpt["x_mean"], ckpt["x_std"])

    def _ensure_minilm(self):
        if self._minilm is None:
            hf_home = os.getenv("HF_HOME", "D:/BookVerseData/hf_cache")
            Path(hf_home).mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = hf_home
            from sentence_transformers import SentenceTransformer

            self._minilm = SentenceTransformer(self.manifest["minilm_model"], device="cpu")
            self._minilm.eval()
        return self._minilm

    def embed_text(self, text: str, emb_name: str | None = None) -> np.ndarray:
        target = emb_name or self.item_emb_name
        if target == "minilm":
            model = self._ensure_minilm()
            with torch.inference_mode():
                v = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
            return v.astype(np.float32)
        if target == "tfidf_svd":
            if self._tfidf_vec is None:
                self._tfidf_vec = joblib.load(self.emb_dir / "tfidf_vectorizer.joblib")
                self._tfidf_svd = joblib.load(self.emb_dir / "tfidf_svd.joblib")
            sp = self._tfidf_vec.transform([text])
            v = self._tfidf_svd.transform(sp)[0].astype(np.float32)
            n = float(np.linalg.norm(v))
            return (v / n) if n > 1e-8 else v
        if target == "word2vec":
            if self._w2v_model is None:
                from gensim.models import Word2Vec

                self._w2v_model = Word2Vec.load(str(self.emb_dir / "word2vec.model"))
                self._w2v_idf = joblib.load(self.emb_dir / "word2vec_idf.joblib")
            toks = tokenize_for_traditional(text)
            vecs, ws = [], []
            for t in toks:
                if t in self._w2v_model.wv:
                    vecs.append(self._w2v_model.wv[t])
                    ws.append(self._w2v_idf.get(t, 1.0))
            if not vecs:
                return np.zeros(self._w2v_model.vector_size, dtype=np.float32)
            w = np.asarray(ws, dtype=np.float32)[:, None]
            v = (np.asarray(vecs, dtype=np.float32) * w).sum(axis=0) / max(1e-8, float(w.sum()))
            n = float(np.linalg.norm(v))
            return (v / n) if n > 1e-8 else v
        raise ValueError(f"Unsupported embedding name: {target}")

    def embed_and_map_book(
        self,
        title: str,
        authors: list[str],
        genres: list[str],
        description: str,
        series: list[str] | None = None,
        language_code: str = "",
        publisher: str = "",
    ) -> tuple[np.ndarray, np.ndarray, str]:
        doc = build_book_document(
            title=title,
            authors=authors,
            genres=genres,
            description=description,
            series=series,
            language_code=language_code,
            publisher=publisher,
            max_chars=int(self.manifest.get("max_text_chars", 2000)),
        )
        emb = self.embed_text(doc, emb_name=self.item_emb_name)
        factor = self._item_mapper_fn(emb.reshape(1, -1))[0].astype(np.float32)
        if factor.shape != (self.rank,) or not np.isfinite(factor).all():
            raise ValueError("Generated book factor failed shape/finiteness validation.")
        return emb, factor, doc

    def map_user_preferences(
        self,
        book_emb_map: dict[str, np.ndarray],
        book_genres_map: dict[str, list[str]],
        rated_books: list[tuple[str, float]] | None = None,
        favorite_genres: list[str] | None = None,
        interest_text: str | None = None,
    ) -> np.ndarray:
        emb_dim = 384 if self.user_emb_name == "minilm" else (200 if self.user_emb_name == "word2vec" else 256)
        # Detect actual dim from book_emb_map if non-empty
        if book_emb_map:
            emb_dim = int(next(iter(book_emb_map.values())).shape[0])
        interest_emb = None
        if interest_text and interest_text.strip() and self.user_emb_name == "minilm":
            interest_emb = self.embed_text(interest_text.strip(), emb_name="minilm")
        feat = build_single_user_feature(
            book_emb_map=book_emb_map,
            book_genres_map=book_genres_map,
            genre_to_idx=self.genre_to_idx,
            emb_dim=emb_dim,
            rated_books=rated_books,
            favorite_genres=favorite_genres,
            interest_emb=interest_emb,
        )
        p = self._user_mapper_fn(feat.reshape(1, -1))[0].astype(np.float32)
        if p.shape != (self.rank,) or not np.isfinite(p).all():
            raise ValueError("Generated user factor failed shape/finiteness validation.")
        return p
