from pathlib import Path
import importlib.util
import sys
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('first_evaluate',D.parent/'evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
ev.D=D
ev.prior.PANELS.update({'select':(18_120_000,[2,14,10,11,0,13,15,17,5,6,18,22],'train'),
                        'all-layout':(18_130_000,list(range(24)),'train')})
if __name__=='__main__':
    for tag in sys.argv[2:]:
        ev.evaluate(sys.argv[1],tag,ev.START if tag=='parent' else D/(tag+'.pt'))
