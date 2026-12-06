"""Select a foot/axis-specific IK Actor and measure its independent goal conversion."""
import argparse,json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from check import HERE
from optimize import assess,ranking,read

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--square",action="store_true")
    args=p.parse_args()
    group="square" if args.square else "toe"
    arms=["square-left","square-both","square-centered"] if args.square else ["toe-left","toe-right","toe-both","toe-lateral","toe-height"]
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        train=assess(pool,arms,"train")
        first=sorted(arms,key=lambda n:ranking(train[n]),reverse=True)[:2]
        train2=assess(pool,first,"train2")
        top=max(first,key=lambda n:(train[n]["goals"]+train2[n]["goals"],
                                    -train[n]["falls"]-train2[n]["falls"],
                                    train[n]["effective"]+train2[n]["effective"]))
        result={"train":{"parent":read("train","parent"),**train},
                "train2":{"parent":read("train2","parent"),**train2},"frozen":top}
        (HERE/f"{group}-freeze.json").write_text(json.dumps(result,indent=2))
        focus=assess(pool,["parent",top],f"{group}-focus")
        result["focus"]=focus
        if focus[top]["goals"]>focus["parent"]["goals"] and focus[top]["falls"]<=focus["parent"]["falls"]+1:
            broad=assess(pool,["parent",top],f"{group}-all")
            result["all"]=broad
            result["status"]="Passed independent focus and all-layout checks" if broad[top]["goals"]>=broad["parent"]["goals"] and broad[top]["falls"]<=broad["parent"]["falls"]+1 else "All-layout transfer insufficient"
        else:
            result["status"]="Focused holdout insufficient"
        (HERE/f"{group}-result.json").write_text(json.dumps(result,indent=2))
        print(result["status"],flush=True)
