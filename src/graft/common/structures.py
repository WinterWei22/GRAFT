"""Uniform molecular representation for every training and inference candidate."""
from rdkit import Chem


def canonical_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("A nonempty SMILES string is required")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid candidate SMILES")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
