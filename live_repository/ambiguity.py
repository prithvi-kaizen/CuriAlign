"""Verify a counterfactual that preserves pre-action inputs but swaps realized usefulness."""

from collections import Counter
from math import log2

from live_repository.benchmark import RUN, catalog, dump, repository, save


def main():
    witnesses=[]
    preview=[]
    for family,n in catalog():
        with repository(family,n) as r:
            new,alias=(r.handles[role] for role in ("fresh_read","alias"))
            first,second=(r.path/(key+".json") for key in (new,alias))
            command="read "+new
            before=r.prompt([])
            scores=[r.q("read "+k,{r.handles["known"]}) for k in (new,alias)]
            assert scores[0]==scores[1]
            observed=r.act(command,[r.known])
            other=r.act("read "+alias,[r.known])
            assert [observed["label"],other["label"]]==["useful","redundant"]
            probe="probe "+r.handles["fresh_probe"]
            result=r.act(probe,[r.known])
            assert result["label"]=="useful"
            request=result["observation"]["input"]
            table=r.table[dump(request)]
            bins=Counter(dump(table[option]) for option in result["before"])
            guaranteed=log2(len(result["before"])/max(bins.values()))
            assert guaranteed>0
            preview.append({"task":r.id,"split":r.split,"command":probe,
                            "proposed_public_input_preview":request,
                            "possible_output_frequencies_before_execution":dict(bins),
                            "guaranteed_minimum_bits":guaranteed})
            a,b=first.read_bytes(),second.read_bytes()
            first.write_bytes(b)
            second.write_bytes(a)
            assert before==r.prompt([])
            swapped=r.act(command,[r.known])
            assert swapped["label"]=="redundant"
            witnesses.append({"task":r.id,"split":r.split,"command":command,
                              "same_scope_other_handle":"read "+alias,"q":scores[0],
                              "public_prefix_unchanged":True,"original":observed,"counterfactual":swapped})
    save(RUN/"ambiguity.json",witnesses)
    save(RUN/"preview-audit.json",preview)
    print(f"Verified {len(witnesses)} same-input counterfactuals and {len(preview)} guaranteed diagnostic previews.")


if __name__=="__main__":
    main()
