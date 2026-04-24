
CHAR_SMI_SET = {"(": 1, ".": 2, "0": 3, "2": 4, "4": 5, "6": 6, "8": 7, "@": 8,
                "B": 9, "D": 10, "F": 11, "H": 12, "L": 13, "N": 14, "P": 15, "R": 16,
                "T": 17, "V": 18, "Z": 19, "\\": 20, "b": 21, "d": 22, "f": 23, "h": 24,
                "l": 25, "n": 26, "r": 27, "t": 28, "#": 29, "%": 30, ")": 31, "+": 32,
                "-": 33, "/": 34, "1": 35, "3": 36, "5": 37, "7": 38, "9": 39, "=": 40,
                "A": 41, "C": 42, "E": 43, "G": 44, "I": 45, "K": 46, "M": 47, "O": 48,
                "S": 49, "U": 50, "W": 51, "Y": 52, "[": 53, "]": 54, "a": 55, "c": 56,
                "e": 57, "g": 58, "i": 59, "m": 60, "o": 61, "s": 62, "u": 63, "y": 64}

CHAR_RNA_SET = {'A': 1, 'T': 2, 'C':3, 'G':4, 'U':5, 
                'a': 1, 't': 2, 'c':3, 'g':4, 'u':5,
                'N':0, '_':0,}

CHAR_PROTEIN_SET = {}
for index in range(26):
    CHAR_PROTEIN_SET[chr(index + 65)] = index + 1
    CHAR_PROTEIN_SET[chr(index + 97)] = index + 1
CHAR_RNA_SET_LEN = len(CHAR_RNA_SET)
CHAR_SMI_SET_LEN = len(CHAR_SMI_SET)
CHAR_PROTEIN_SET_LEN = len(CHAR_PROTEIN_SET)

PT_FEATURE_SIZE = 40