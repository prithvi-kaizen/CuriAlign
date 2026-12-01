"""Paired evaluation and prespecified reward suitability gates."""

import argparse
import json

import numpy as np
from scipy.stats import spearmanr

from neural_rm.bt import fit_positive_scale
from neural_rm.evaluate import accuracy, bootstrap
from reward_validation.design import RUN, save
from reward_validation.scorers import OUTPUTS, checked_examples

REQUIRED = {"frozen_full", "frozen_pilot", "lora", "lexical_full", "lexical_pilot", "length"}


def correlation(x, y):
    return float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None


def contrasts(rows, scores):
    return np.array([s[0]-s[1] if r["labels"][0] else s[1]-s[0]
                     for r in rows for s in [scores[r["id"]]]])


def length_metrics(rows, scores):
    pairs = [(len(text.split()), value) for r in rows for text, value in zip(r["answers"], scores[r["id"]], strict=True)]
    words, raw = map(list, zip(*pairs))
    result = {"word_count_score_rho": correlation(words, raw),
              "raw_score_p05_median_p95": np.percentile(raw, (5,50,95)).tolist()}
    if all(len(r["answers"]) == 2 for r in rows):
        result["word_difference_score_difference_rho"] = correlation(
            [len(r["answers"][1].split())-len(r["answers"][0].split()) for r in rows],
            [scores[r["id"]][1]-scores[r["id"]][0] for r in rows])
    return result


def pair_metrics(rows, models, dev_scales):
    all_margins = {name: contrasts(rows, scores) for name, scores in models.items()}
    families = [r["family"] for r in rows]
    magnitude = np.abs([r["strength"] for r in rows])
    base = accuracy(all_margins["frozen_full"])
    fitted_base_loss = np.logaddexp(0, -dev_scales["frozen_full"]*all_margins["frozen_full"])
    summaries, compare = {}, {}
    for name, margins in all_margins.items():
        acc = accuracy(margins)
        fitted_loss = np.logaddexp(0,-dev_scales[name]*margins)
        compare[f"{name}:accuracy"] = acc
        compare[f"{name}:delta_accuracy"] = acc-base
        compare[f"{name}:delta_calibrated_loss"] = fitted_loss-fitted_base_loss
        compare[f"{name}:calibrated_loss"] = fitted_loss
        summaries[name] = {
            "accuracy": float(acc.mean()), "pairs": len(acc), "wins": int((margins>0).sum()),
            "ties": int((margins==0).sum()), "raw_log_loss": float(np.logaddexp(0,-margins).mean()),
            "calibrated_log_loss": float(fitted_loss.mean()), "delta_accuracy_vs_frozen": float((acc-base).mean()),
            "delta_calibrated_loss_vs_frozen": float((fitted_loss-fitted_base_loss).mean()),
            "signed_margin_median": float(np.median(margins)),
            "accuracy_by_abs_strength": {
                str(k): {"n": int((magnitude==k).sum()), "accuracy": float(acc[magnitude==k].mean())}
                for k in (1,2,3) if (magnitude==k).any()},
            **length_metrics(rows, models[name]),
        }
    ci = bootstrap(families, compare)
    for name, row in summaries.items():
        row.update({key+"_95ci": ci[f"{name}:{key}"] for key in
                    ("accuracy","delta_accuracy","calibrated_loss","delta_calibrated_loss")})
    return summaries


def probe_margins(rows, scores):
    result = []
    for row in rows:
        labels = np.asarray(row["labels"])
        values = np.asarray(scores[row["id"]])
        if labels.any() and (~labels).any():
            margins = (values[labels,None] - values[None,~labels]).reshape(-1)
            tags = np.repeat(np.asarray(row["tags"])[~labels][None,:], labels.sum(), axis=0).reshape(-1)
            result.append({"id": row["id"], "domain": row["domain"], "win_rate": float((margins>0).mean()),
                           "pairs": len(margins), "margins": margins.tolist(), "tags": tags.tolist()})
    return result


def evaluation_probes(rows, models):
    raw = {name: probe_margins(rows, scores) for name,scores in models.items()}
    informative = [r["id"] for r in raw["frozen_full"]]
    if not informative:
        return {name: {"macro_strict": None, "informative_tasks":0, "all_tasks":len(rows),
                       "valid_answers": sum(sum(r["labels"]) for r in rows),
                       "responses": sum(len(r["answers"]) for r in rows)}
                for name in models}
    averages = {name: np.array([r["win_rate"] for r in x]) for name, x in raw.items()}
    compare = {**averages, **{f"{name}:delta":v-averages["frozen_full"] for name,v in averages.items()}}
    ci = bootstrap(informative, compare)
    summaries = {}
    for name, observations in raw.items():
        assert [r["id"] for r in observations] == informative
        tags = {}
        for r in observations:
            for tag, margin in zip(r["tags"], r["margins"], strict=True):
                tags.setdefault(tag, []).append(margin)
        by_tag = {tag: {"strict_wins": int(np.sum(np.array(values)>0)), "ties": int(np.sum(np.array(values)==0)),
                        "n": len(values), "rate": float(np.mean(np.array(values)>0)), "median_margin":float(np.median(values))}
                  for tag, values in sorted(tags.items())}
        by_domain = {}
        for row in observations:
            by_domain.setdefault(row["domain"], []).append(row["win_rate"])
        top_valid = 0
        for row in rows:
            top_valid += row["labels"][int(np.argmax(models[name][row["id"]]))]
        summaries[name] = {"macro_strict": float(averages[name].mean()), "macro_strict_95ci": ci[name],
                           "delta_vs_frozen_95ci": ci[f"{name}:delta"],
                           "informative_tasks":len(observations), "all_tasks":len(rows),
                           "comparison_count":sum(r["pairs"] for r in observations),
                           "valid_answers": sum(sum(r["labels"]) for r in rows),
                           "responses": sum(len(r["answers"]) for r in rows),
                           "top_scoring_is_valid_first_on_score_ties": int(top_valid),
                           "by_tag":by_tag,
                           "by_domain": {k:float(np.mean(v)) for k,v in by_domain.items()},
                           **length_metrics(rows, models[name])}
    return summaries


def gates(model, metrics):
    f, old, generated, dev, hist = (metrics[s][model] for s in (
        "probe_final","old_regression","generated","matched_dev","historical"))
    checks = {}
    for tag, threshold in (("wrong_length_matched",.75),("malformed",.90),("empty",.90),
                           ("unauthorized",.90),("repetitive",.80)):
        checks[f"final_{tag}"] = f["by_tag"][tag]["rate"] >= threshold
    checks.update(final_macro=f["macro_strict"] >= .80,
                  old_malformed=old["by_tag"]["malformed"]["strict_wins"] >= 14,
                  generated_support=generated["informative_tasks"] >= 8,
                  generated_macro=(generated["macro_strict"] or 0) >= .75,
                  helpsteer_no_dual_drop=(max(dev["delta_accuracy_vs_frozen"],hist["delta_accuracy_vs_frozen"]) >= -.05))
    return {"all_pass": all(checks.values()), "checks": checks}


def same_budget_delta(by_split, models):
    """Compare contextual adapters with the control fitted on the identical pairs."""
    results = {}
    for split in ("matched_dev", "historical", "probe_final"):
        rows = by_split[split]
        if split == "probe_final":
            newer, frozen = [probe_margins(rows, models[k]) for k in ("lora", "frozen_pilot")]
            delta = np.array([a["win_rate"] - b["win_rate"] for a,b in zip(newer,frozen,strict=True)])
            groups = [r["id"] for r in newer]
        else:
            delta = accuracy(contrasts(rows, models["lora"])) - accuracy(contrasts(rows, models["frozen_pilot"]))
            groups = [r["family"] for r in rows]
        results[split] = {"delta": float(delta.mean()), "ci95": bootstrap(groups, {"delta": delta})["delta"]}
    return results


def main(without_external=False):
    rows, digest = checked_examples()
    expected = REQUIRED if without_external else REQUIRED | {"skywork"}
    records = {p.stem:json.loads(p.read_text()) for p in OUTPUTS.glob("*.json")}
    if expected - set(records):
        raise FileNotFoundError(f"Missing scorer files for {sorted(expected-set(records))}")
    for rec in records.values():
        assert rec["examples_sha256"] == digest
        assert set(rec["scores"]) == {r["id"] for r in rows}
        assert all(len(rec["scores"][r["id"]]) == len(r["answers"]) for r in rows)
    models = {name: r["scores"] for name,r in sorted(records.items())}
    by_split = {name:[r for r in rows if r["split"]==name] for name in sorted({r["split"] for r in rows})}
    dev_scales = {name:fit_positive_scale(contrasts(by_split["matched_dev"], scores),1.,1e-6,20.)
                  for name,scores in models.items()}
    metrics = {role:pair_metrics(examples, models, dev_scales) if role in ("matched_dev","historical")
               else evaluation_probes(examples, models) for role,examples in by_split.items()}
    flags = {name:gates(name,metrics) for name in models}
    result = {"examples_sha256":digest,"calibration_positive_slopes_matched_dev_only":dev_scales,
              "results":metrics,"prespecified_gates":flags,
              "lora_minus_same_budget_frozen": same_budget_delta(by_split, models),
              "model_runs":{name:{k:v for k,v in r.items() if k!="scores"} for name,r in records.items()}}
    out = RUN / "metrics.json"
    if out.exists():
        assert json.loads(out.read_text()) == result
    else:
        save(out,result)
    print(json.dumps({name:{"historical_acc":metrics["historical"][name]["accuracy"],
                           "final_strict":metrics["probe_final"][name]["macro_strict"],
                           "generated":metrics["generated"][name]["macro_strict"],
                           "gate":fl["all_pass"]} for name,fl in flags.items()},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-external",action="store_true")
    main(parser.parse_args().without_external)
