from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
_taut = rdMolStandardize.TautomerEnumerator()

def official_ik14(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_taut.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None