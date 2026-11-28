# MD code and small numerical evidence

[中文](README_ZH.md)

Included: the exact15 NVT/NPT/production MDP sets, recorded velocity seeds, original run/preparation/identity-corrected PB source,30030 RMSD rows and3030 full-precision per-frame energy records. The large minimized systems, force-field tree, trajectories and simulation binaries are **not included**. Expected external resource names/hashes are in`external_resources.json`.

MD has simulation states and force-field parameters, not neural "weights". To run, install GROMACS2025.1, allocate one GPU and supply an external resource directory containing`systems/apt1..5/{em.gro,mole.top,*.itp,index.ndx}` and`forcefield/amber99sb-ildn.ff/`:

```bash
python MD/run.py --apt 1 --rep 1 --resources /external/MD --output /new/apt1_rep01
# Add --execute only for an intended simulation.
```

Without`--execute`, only commands are printed. Execution checks resource hashes and refuses to overwrite an output directory. The recorded source for these resources is`/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/`; this author path is provenance, not a public download service. The earlier independent review copy also retains these inputs outside the Git working tree.

Protocol:500ps NVT,2ns NPT at310K/1bar/C-rescale, then100ns **NVT** production/Nose–Hoover. Three velocity-initialized replicates per candidate share the minimized starting structure. All parameters are in the MDP files. Recreating solvation/protonation from CIF may change the system and is not claimed equivalent.

`python analysis/reproduce.py` verifies saved numerical outputs and plots without external simulation resources. RNA RMSD uses protein-backbone fitting and all RNA atoms including hydrogens. Corrected energy uses79.9–100ns,202 frames/replicate, TOTAL_STP=VDWAALS+EEL+EPB+ENPOLAR+EDISPER, no entropy correction. Error bars are sample SD across three replicate means. CSV verification cannot independently recompute coordinate fitting or PB physics; full PB intermediates remain external.
