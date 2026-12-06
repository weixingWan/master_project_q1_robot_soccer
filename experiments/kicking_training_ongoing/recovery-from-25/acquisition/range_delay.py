"""Give the ordinary far approach time to look before amplifying blind search.

Use a measured load-transfer cue from the historical projected gravity. The
protected gait's forward tilt crosses 0.035 roughly 0.30 s after reset in the
archived acquisition demonstrations. Frame 49 therefore distinguishes stable
launch from a prolonged blind approach without an elapsed-time or layout input.
"""
import json
import torch
from panel import D,review
p=json.loads((D/'range-fit.json').read_text());source=D/'ranged-reach.pt'
assert review.digest(source)==p['models']['ranged-reach']['sha256']
ck=torch.load(source,map_location='cpu',weights_only=True);w=ck['actor']
early=p['early_encoder'];search=p['search_rows'];close=p['continuation_rows']
for row,shift in zip(early[2:4],[1.,-1.]):
    w['encoder.0.weight'][row].zero_()
    for lag in p['sensor_lags']:
        w['encoder.0.weight'][row,79*lag+6]=2.1*.8660254
        w['encoder.0.weight'][row,79*lag+7]=-2.1*.5
        w['encoder.0.weight'][row,79*lag+8]=-2.1*1.38
    w['encoder.0.bias'][row]=-2.1*3.25+shift
for row,shift in zip(early[4:],[1.,-1.]):
    w['encoder.0.weight'][row].zero_()
    w['encoder.0.weight'][row,49*79]=220.
    w['encoder.0.bias'][row]=-220.*.035+shift
for row in close:w['encoder.2.weight'][row,early[4:]]=0.
for row in search:
    w['encoder.2.weight'][row,early[4:]]=torch.tensor([4.5,-4.5])
    w['encoder.2.bias'][row]-=9.
dest=D/'ranged-delayed.pt';torch.save(ck,dest)
meta={'sha256':review.digest(dest),'source':p['models']['ranged-reach']['sha256'],'lag':49,
      'forward_tilt_threshold':.035,'pretransfer_score_penalty':9.,'direction':[.8660254,-.5]}
review.dump(D/'range-delay.json',meta)
