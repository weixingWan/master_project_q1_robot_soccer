import torch
from panels import HERE,PANELS,atomic,evaluate
torch.set_num_threads(1)
PANELS.update({"range-focus":(9716000,[6,7,8,9,10,11]*3),"range-all":(9718000,list(range(24)))})
result={"name":"range-release","rule":"Strictly more goals and at most two extra falls in each panel."}
for panel in ("range-focus","range-all"):
    old=evaluate("incumbent",panel);new=evaluate("range-release",panel)
    result[panel]={"incumbent":old,"range-release":new}
    if new["goals"]<=old["goals"] or new["falls"]>old["falls"]+2:
        result["conclusion"]="Did not pass "+panel;break
else:result["conclusion"]="Passed both independent panels"
atomic(HERE/"range-decision.json",result)
