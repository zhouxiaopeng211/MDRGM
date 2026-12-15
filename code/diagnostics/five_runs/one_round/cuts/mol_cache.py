"""Build structure-only two-cut training caches. No test labels or test graphs."""
from pathlib import Path
import os, sys
OUT = Path(__file__).resolve().parent
PARENT = OUT.parent
sys.path[:0] = [str(PARENT), str(PARENT/'vendor')]
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PARENT/'vendor'), os.getenv("PYTHONPATH")]))
from mol_one import ChemicalEdges, data, torch, RDLogger
torch.set_num_threads(2)
RDLogger.DisableLog('rdApp.*')

if __name__ == '__main__':
    for name in ('Tox21','BBBP','ESOL'):
        folder,_,dev,*_ = data(name)
        print('Generating fragments',name,flush=True)
        chem = ChemicalEdges(dev.smiles.to_dict(), OUT/'mol'/name/'cache', True, mmp_max_cuts=2)
        print('Complete',name,len(chem._pairs),flush=True)
