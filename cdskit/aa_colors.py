"""Amino-acid colors shared by CDS logos and protein alignments."""

# The original CDS alignment colors group amino acids by properties.
CDSKIT = {
    aa: color
    for group, color in (
        ("DE", "#d73027"),
        ("KRH", "#4575b4"),
        ("STNQ", "#74add1"),
        ("AVILM", "#66bd63"),
        ("FWY", "#1a9850"),
        ("G", "#fdae61"),
        ("P", "#f46d43"),
        ("C", "#ffd92f"),
    )
    for aa in group
}

# Light backgrounds for dark letters. Each state gets its own color so
# alternatives within a chemical group remain visible in posterior bars.
MUTED = {
    "A": "#adcdb5",
    "C": "#e8b577",
    "D": "#dc8987",
    "E": "#f3b9aa",
    "F": "#70b8b3",
    "G": "#edda9c",
    "H": "#b5abce",
    "I": "#a2b781",
    "K": "#94bbdf",
    "L": "#78aa92",
    "M": "#cd93b6",
    "N": "#9ad2de",
    "P": "#e4a17e",
    "Q": "#b7c8e5",
    "R": "#7e9ecb",
    "S": "#c4de9e",
    "T": "#91cdb1",
    "V": "#d2ce91",
    "W": "#9788b7",
    "Y": "#e3b9d2",
}

# GeneGalleon's ggmsa LETTER colors, with Q distinguished from P.
VIVID = {
    "A": "#FF5005",
    "C": "#990000",
    "D": "#740AFF",
    "E": "#E0FF66",
    "F": "#00998F",
    "G": "#5EF1F2",
    "H": "#FF0010",
    "I": "#426600",
    "K": "#FFA405",
    "L": "#003380",
    "M": "#C20088",
    "N": "#9DCC00",
    "P": "#94FFB5",
    "Q": "#F8766D",
    "R": "#FFCC99",
    "S": "#2BCE48",
    "T": "#005C31",
    "V": "#4C005C",
    "W": "#993F00",
    "Y": "#F0A3FF",
}

PALETTES = {"muted": MUTED, "cdskit": CDSKIT, "vivid": VIVID}
DEFAULT_PALETTE = "muted"


def get_aa_palette(name=None):
    """Use one default for amino acids in both CDS and protein alignments."""
    return PALETTES[DEFAULT_PALETTE if name is None else name]
