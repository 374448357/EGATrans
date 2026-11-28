# Initial single-strand sequences and AF model0 structures

[中文](README_ZH.md)

`data/initial_sequences.csv` and FASTA contain five RNA candidates before MD. `structures/*model_0.cif` are the original AF-predicted conformations. Model0 is an output index, not a claim of best confidence. "Initial" means pre-MD, not experimental selection round0.

`structure_mapping.json` checks exact RNA-sequence equality against the original MD RNA topology. In particular, apt2 maps to`fold_7_model_0.cif`; filenames are not candidate identities. No sequence is redesigned and no new structure prediction is performed here.

Open the CSV/FASTA and the corresponding CIF to inspect the inputs. For simulation use`MD/run.py` with external minimized systems; the source preparation code is retained under provenance. Original AF command/version/seed metadata is incomplete, so a fresh AF prediction is not promised to reproduce identical coordinates.

Full candidate pools, feature caches and archived large screening tables are intentionally outside this Git tree. This small structure-input section does not claim to reproduce all wet-lab SELEX read processing or the complete historical screening workflow.
