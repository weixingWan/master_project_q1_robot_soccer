import torch
from panels import HERE,PANELS,evaluate,atomic
torch.set_num_threads(1)
p="projection-focus";PANELS[p]=(9720000,[6,7,8,9,10,11]*3)
a=evaluate("incumbent",p);b=evaluate("goal-projected",p)
atomic(HERE/"projection-screen.json",dict(incumbent=a,candidate=b,advances=b["goals"]>a["goals"] and b["falls"]<=a["falls"]+2))
