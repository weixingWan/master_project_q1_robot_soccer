"""Use measured close-ball lateral error during visual tracking after acquisition."""
import json
import torch
from panel import D,review
p=json.loads((D/'range-fit.json').read_text());source=D/'ranged-reach.pt'
assert review.digest(source)==p['models']['ranged-reach']['sha256']
ck=torch.load(source,map_location='cpu',weights_only=True);w=ck['actor']
early=p['early_encoder'];search=p['search_rows'];close=p['continuation_rows']
# One forward-right ray covers this camera sector; the other detector estimates
# observed short-range lateral error from six distinct recent camera deliveries.
for row,offset in zip(early[2:4],[1.,-1.]):
    w['encoder.0.weight'][row].zero_()
    for lag in p['sensor_lags']:
        w['encoder.0.weight'][row,79*lag+6]=2.1*.8660254
        w['encoder.0.weight'][row,79*lag+7]=-2.1*.5
        w['encoder.0.weight'][row,79*lag+8]=-2.1*1.38
    w['encoder.0.bias'][row]=-2.1*3.25+offset
for row,offset in zip(early[4:],[1.,-1.]):
    w['encoder.0.weight'][row].zero_()
    for lag in range(0,12,2):
        w['encoder.0.weight'][row,79*lag+7]=-4.
        w['encoder.0.weight'][row,79*lag+8]=-4.*.17
    w['encoder.0.bias'][row]=-4.*.62+offset
for row,offset in zip(close,[1.,-1.]):
    base=w['encoder.2.weight'][search[0]].clone()
    # The shared search row contains v - 34*C. Recover the supervised eligibility signal.
    base[early[:2]]=0.
    w['encoder.2.weight'][row]=.35*base
    for pair,coef in [(early[:2],34.),(early[2:4],-34.),(early[4:],15.)]:
        w['encoder.2.weight'][row,pair]=torch.tensor([coef*.5,-coef*.5])
    w['encoder.2.bias'][row]=.35*(w['encoder.2.bias'][search[0]]-1.)+4.-34.-15.+offset
    w['encoder.4.weight'][:,row]*=.50/.70
out=D/'ranged-track.pt';torch.save(ck,out)
review.dump(D/'track-fit.json',dict(sha256=review.digest(out),source=review.digest(source),
          right_ball_tracking_window_s=.24,tracking_gain=.5,target_lateral_deadband_m=.17))
