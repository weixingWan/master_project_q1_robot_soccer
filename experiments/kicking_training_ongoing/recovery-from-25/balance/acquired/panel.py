from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from screen import review
review.ROOT=D
review.PANELS['acquired']=(16_044_000,[10,11,10,11,7,22,12,18,10,11,4,9,10,11],'train')
for tag in sys.argv[1:]:
    path=D.parents[1]/'acquisition/latent-strong.pt' if tag=='acquisition' else D/(tag+'.pt')
    review.evaluate('acquired',tag,path)
