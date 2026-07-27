"""Fold-fitted representations specified by the manuscript.

All representation fitting happens after an outer fold has been selected.  In particular,
descriptor cleaning, PCA components, fingerprint vocabulary, and sequence vocabulary never
inspect validation or test molecules while being fitted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import selfies
from mordred import Calculator, descriptors as mordred_descriptors
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# Mordred uses very large finite sentinels (for example 100000000 for Radius)
# when a descriptor calculation is undefined.  They are calculation failures,
# not physically meaningful descriptor values, and must be handled like NaN.
_MORDRED_FAILURE_SENTINEL = 100_000_000.0


def _clean_descriptor_values(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    mordred_columns = [column for column in numeric.columns if str(column).startswith("mordred__")]
    # Do not apply this bound to RDKit descriptors: for example Ipc can be
    # legitimately larger than 1e6 for large molecules.
    numeric.loc[:, mordred_columns] = numeric.loc[:, mordred_columns].mask(
        numeric.loc[:, mordred_columns].abs() >= _MORDRED_FAILURE_SENTINEL
    )
    return numeric


def _mordred_frame(smiles: list[str]) -> pd.DataFrame:
    calculator = Calculator(mordred_descriptors, ignore_3D=True)
    molecules = [Chem.MolFromSmiles(item) for item in smiles]
    # Force serial calculation: parallel Mordred opens a local manager socket, which is both
    # unnecessary for this small data set and unavailable on several shared/HPC runners.
    mordred = calculator.pandas(molecules, nproc=1, quiet=True)
    rdkit = pd.DataFrame(
        [[function(molecule) for _, function in Descriptors._descList] for molecule in molecules],
        columns=[f"rdkit__{name}" for name, _ in Descriptors._descList],
    )
    mordred.columns = [f"mordred__{column}" for column in mordred.columns]
    combined = pd.concat([rdkit.reset_index(drop=True), mordred.reset_index(drop=True)], axis=1)
    return _clean_descriptor_values(combined)


def build_descriptor_cache(smiles: list[str]) -> pd.DataFrame:
    """Calculate raw descriptors once; later fold-specific cleaning remains leakage-safe."""
    raw = _mordred_frame(smiles)
    raw.insert(0, "canonical_smiles", smiles)
    return raw.set_index("canonical_smiles", drop=True)


class DescriptorFeatures:
    def __init__(self, scale: bool = True, raw_cache: pd.DataFrame | None = None):
        self.scale = scale
        self.raw_cache = raw_cache

    def _raw(self, smiles: list[str]) -> pd.DataFrame:
        if self.raw_cache is None:
            return _mordred_frame(smiles)
        missing = set(smiles) - set(self.raw_cache.index)
        if missing:
            raise ValueError(f"Descriptor cache is missing {len(missing)} molecule(s).")
        # Apply cleaning here too so older descriptor caches cannot preserve
        # finite Mordred failure sentinels.
        return _clean_descriptor_values(self.raw_cache.loc[smiles].reset_index(drop=True))

    def fit(self, smiles: list[str]) -> "DescriptorFeatures":
        raw = self._raw(smiles)
        valid = raw.columns[raw.notna().all() & (raw.nunique(dropna=False) > 1)]
        self.columns = list(valid)
        self.imputer = SimpleImputer(strategy="median").fit(raw[self.columns])
        self.scaler = StandardScaler().fit(self.imputer.transform(raw[self.columns])) if self.scale else None
        return self

    def transform(self, smiles: list[str]) -> np.ndarray:
        raw = self._raw(smiles).reindex(columns=self.columns)
        values = self.imputer.transform(raw)
        return self.scaler.transform(values) if self.scaler is not None else values


class EmbeddingFeatures:
    def __init__(self, dimensions: int = 100, raw_cache: pd.DataFrame | None = None):
        self.dimensions = dimensions
        self.descriptors = DescriptorFeatures(scale=True, raw_cache=raw_cache)

    def fit(self, smiles: list[str]) -> "EmbeddingFeatures":
        x = self.descriptors.fit(smiles).transform(smiles)
        self.pca = PCA(n_components=min(self.dimensions, x.shape[0] - 1, x.shape[1]), random_state=20260624).fit(x)
        return self

    def transform(self, smiles: list[str]) -> np.ndarray:
        return self.pca.transform(self.descriptors.transform(smiles))


class FingerprintFeatures:
    """Unhashed radius-8 *binary* Morgan fingerprints, the final manuscript choice."""
    def _records(self, smiles: list[str]) -> list[dict[str, int]]:
        records: list[dict[str, int]] = []
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=8)
        for item in smiles:
            fingerprint = generator.GetSparseFingerprint(Chem.MolFromSmiles(item))
            records.append({str(key): 1 for key in fingerprint.GetOnBits()})
        return records

    def fit(self, smiles: list[str]) -> "FingerprintFeatures":
        self.vectorizer = DictVectorizer(sparse=False).fit(self._records(smiles))
        return self

    def transform(self, smiles: list[str]) -> np.ndarray:
        return self.vectorizer.transform(self._records(smiles))


@dataclass
class SequenceFeatures:
    kind: str

    def _tokens(self, value: str) -> list[str]:
        return list(value) if self.kind == "smiles" else list(selfies.split_selfies(selfies.encoder(value)))

    def fit(self, smiles: list[str]) -> "SequenceFeatures":
        vocabulary = sorted({token for item in smiles for token in self._tokens(item)})
        self.token_to_id = {token: index + 1 for index, token in enumerate(vocabulary)}
        self.length = max(len(self._tokens(item)) for item in smiles)
        return self

    @property
    def vocabulary_size(self) -> int:
        return len(self.token_to_id) + 1

    def transform(self, smiles: list[str]) -> np.ndarray:
        values = np.zeros((len(smiles), self.length), dtype=np.int64)
        for row, item in enumerate(smiles):
            ids = [self.token_to_id.get(token, 0) for token in self._tokens(item)][: self.length]
            values[row, : len(ids)] = ids
        return values


def feature_builder(representation: str, model: str, descriptor_cache: pd.DataFrame | None = None):
    if representation == "descriptors":
        return DescriptorFeatures(scale=model not in {"xgboost", "random_forest"}, raw_cache=descriptor_cache)
    if representation == "embeddings":
        return EmbeddingFeatures(100, raw_cache=descriptor_cache)
    if representation == "fingerprints":
        return FingerprintFeatures()
    if representation in {"smiles", "selfies"}:
        return SequenceFeatures(representation)
    raise ValueError(f"Representation {representation!r} is not a tabular or sequence representation.")
