from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from sklearn.feature_extraction.text import TfidfVectorizer


DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]


class Featurizer:
    def __init__(self, representation: str, random_state: int = 0):
        self.representation = representation
        self.random_state = random_state
        self._vectorizer: TfidfVectorizer | None = None

    def fit(self, smiles: list[str]) -> "Featurizer":
        if self.representation == "smiles_char":
            self._vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), max_features=1024, dtype=np.float64)
            self._vectorizer.fit(smiles)
        return self

    def transform(self, smiles: list[str]) -> np.ndarray:
        if self.representation == "rdkit_2d":
            return np.asarray([[function(Chem.MolFromSmiles(smi)) for _, function in Descriptors._descList] for smi in smiles], dtype=float)
        if self.representation == "morgan_r2_1024":
            rows = []
            for smi in smiles:
                fingerprint = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), radius=2, nBits=1024)
                row = np.zeros(1024, dtype=float)
                DataStructs.ConvertToNumpyArray(fingerprint, row)
                rows.append(row)
            return np.asarray(rows)
        if self.representation == "molecular_basic":
            return np.asarray([[Descriptors.MolWt(m := Chem.MolFromSmiles(smi)), Descriptors.MolLogP(m), Descriptors.TPSA(m), Descriptors.NumRotatableBonds(m), Descriptors.RingCount(m)] for smi in smiles], dtype=float)
        if self.representation == "smiles_char":
            if self._vectorizer is None:
                raise RuntimeError("SMILES vectorizer was not fitted.")
            return self._vectorizer.transform(smiles).toarray()
        if self.representation == "rdkit_plus_morgan":
            return np.hstack([Featurizer("rdkit_2d").transform(smiles), Featurizer("morgan_r2_1024").transform(smiles)])
        raise ValueError(f"Unknown representation: {self.representation}")
