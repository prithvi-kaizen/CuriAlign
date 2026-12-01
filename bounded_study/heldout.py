"""Compare raw errors on familiar and held-out trajectories without refitting."""

import json
import numpy as np

from bounded_study.fixtures import RUN,save


def main():
    rows=json.loads((RUN/"icm_scores.json").read_text())
    cache=np.load(RUN/"transitions.npz",allow_pickle=False)
    errors=np.load(RUN/"icm_token_scores.npz",allow_pickle=False)
    token_role=np.repeat([r["role"] for r in rows],np.diff(cache["offsets"]))
    output={}
    for role in ("train","calibration","final"):
        mask=(token_role==role)&cache["valid"]
        output[role]={"tokens":int(mask.sum()),
                      "squared_loss_initial":float((errors["distance_initial"][mask]**2).mean()/2),
                      "squared_loss_trained":float((errors["distance_trained"][mask]**2).mean()/2)}
    result={}
    for other in ("calibration","final"):
        result[other]={}
        for col in ("raw_error","untrained_error","icm","surprisal","frequency_novelty","n"):
            a=np.asarray([r[col] for r in rows if r["role"]=="train" and r["n"]])
            b=np.asarray([r[col] for r in rows if r["role"]==other and r["n"]])
            result[other][col]=float(((np.sign(b[:,None]-a)+1)/2).mean())
    save(RUN/"icm_heldout.json",{"losses":output,"larger_value_distinguishes_heldout_auc":result})
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
