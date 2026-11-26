"""Residue constants. Atom37 order and chi definitions follow AlphaFold's
`residue_constants`, which is what La-Proteina's featurizer assumes."""

# Atom37: La-Proteina indexes Ca at position 1 and feeds coordinates in NANOMETRES.
ATOM37 = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD",
    "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3",
    "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2",
    "CZ3", "NZ", "OXT",
]
ATOM37_INDEX = {a: i for i, a in enumerate(ATOM37)}
CA_INDEX = 1

AA3 = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
THREE_TO_ONE = dict(zip(AA3, "ARNDCQEGHILKMFPSTWYV"))
AA_INDEX = {a: i for i, a in enumerate(AA3)}

# Atoms defining chi1..chi4 per residue type.
CHI_ATOMS = {
    "ALA": [],
    "GLY": [],
    "ARG": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "NE"], ["CG", "CD", "NE", "CZ"]],
    "ASN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "ASP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "CYS": [["N", "CA", "CB", "SG"]],
    "GLN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "OE1"]],
    "GLU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "OE1"]],
    "HIS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "ND1"]],
    "ILE": [["N", "CA", "CB", "CG1"], ["CA", "CB", "CG1", "CD1"]],
    "LEU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "LYS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "CE"], ["CG", "CD", "CE", "NZ"]],
    "MET": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "SD"],
            ["CB", "CG", "SD", "CE"]],
    "PHE": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "PRO": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"]],
    "SER": [["N", "CA", "CB", "OG"]],
    "THR": [["N", "CA", "CB", "OG1"]],
    "TRP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "TYR": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "VAL": [["N", "CA", "CB", "CG1"]],
}

# Chi angles that are 180-degree periodic (terminal symmetric group): the two
# branch atoms are chemically equivalent, so chi and chi+180 are the same state.
CHI_PI_PERIODIC = {"ASP": [1], "GLU": [2], "PHE": [1], "TYR": [1]}

# Residues whose chi1 has a meaningful p/t/m rotamer state. PRO is excluded:
# its chi1 is locked near +/-30 deg by the pyrrolidine ring (endo/exo pucker),
# so the staggered p/t/m partition is meaningless for it.
ROTAMER_RESIDUES = sorted(set(CHI_ATOMS) - {"ALA", "GLY", "PRO"})

# Maximum solvent-accessible surface area per residue, A^2 (Tien et al. 2013,
# theoretical values). Used to turn absolute SASA into relative SASA.
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

# DSSP 8-state -> 3-state (Q3). Coil is the catch-all.
DSSP8_TO_3 = {"H": "H", "G": "H", "I": "H", "E": "E", "B": "E",
              "T": "C", "S": "C", "C": "C", " ": "C", "P": "C"}
