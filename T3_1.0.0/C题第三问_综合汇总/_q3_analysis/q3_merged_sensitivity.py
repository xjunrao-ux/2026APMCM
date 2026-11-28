"""Check sensitivity of the consolidated playback results without changing the main fit."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import q3_merged as m


def fixed_specs(selection):
    specs = []
    for scan, base, extra in zip(selection, (m.OCC_SD, m.COMBO_SD), (.65, .55)):
        x=m.features(m.CTYPE,m.CTX,m.D,m.N,scan["structure"])
        sd=np.r_[base[:8],np.full(x.shape[1]-8,extra)]*scan["scale"]
        specs.append((x,sd))
    return specs


def paired_equal_distance():
    same=m.D[m.NAT]==m.D[m.CON]
    left,right=m.YCODE[m.NAT[same]],m.YCODE[m.CON[same]]
    plus=np.sum((left>0)&(right==0))
    minus=np.sum((left==0)&(right>0))
    delta=np.eye(8)[left]-np.eye(8)[right]
    stat=np.abs(delta.sum(axis=0)).sum()/(2*len(delta))
    rng=np.random.default_rng(341674)
    above=0
    for start in range(0,99999,1000):
        k=min(1000,99999-start)
        signs=2*rng.integers(0,2,size=(k,len(delta)))-1
        above+=(np.abs(signs@delta).sum(axis=1)/(2*len(delta))>=stat).sum()
    return {"n":len(delta),"natural":(left>0).sum(),"control":(right>0).sum(),
            "only_natural":plus,"only_control":minus,
            "mcnemar_p":binomtest(int(plus),int(plus+minus),.5).pvalue,
            "tv":stat,"permutation_p":(above+1)/100000}


def run(model):
    occ=tuple(map(np.asarray,model["occurrence_coefficients"]))
    primary=model["occurrence_selection"]
    fits=[(np.asarray(columns),np.asarray(coef)) for columns,coef in model["timing_coefficients"]]
    strong=[(np.asarray(gate),np.asarray(amount)) for gate,amount in model["strength_coefficients"]]
    w=np.ones(m.N.size)
    size=model["group_size"]
    baseline=model["strength_baseline"]
    family=model["count_family"]

    def best(structure,metric):
        return min((r for r in model["occurrence_cv"] if r["structure"]==structure),key=lambda r:r[metric])

    g0,g1=primary
    log_add=best("log_additive","gate_nll")
    linear=best("linear_full_context","gate_nll")
    conditional_add=best("linear_additive","mix_nll_given_event")
    alternatives=[
        ("main",primary),
        ("additive_gate",[log_add,g1]),
        ("linear_gate",[linear,g1]),
        ("both_additive",[log_add,conditional_add]),
        ("mix_sd_half",[g0,{**g1,"scale":g1["scale"]/2}]),
        ("mix_sd_double",[g0,{**g1,"scale":g1["scale"]*2}]),
    ]
    output={}
    for name,selection in alternatives:
        beta=occ if name=="main" else m.fit_occurrence(w,fixed_specs(selection))
        gp=m.prepare_grids(selection,size)
        p=m.predictions(gp,beta,fits,strong,family,baseline)
        output[name]={"selection":selection,"natural_minus_control_response":p["response_contrasts"][3],
                      "natural_minus_control_combos":p["combo_contrasts"][3],
                      "natural_factor_changes":p["what_changes"][:,1],
                      "factor_diffs_of_diffs":p["what_changes"][:,2]}
    np.testing.assert_allclose(output["main"]["natural_minus_control_response"],
                               np.asarray(model["estimates"]["response_contrasts"])[3,:,0])

    grids=m.prepare_grids(primary,size)
    main=m.predictions(grids,occ,fits,strong,family,baseline)
    changed=fits.copy()
    for i in (0,3):
        terms,coef=fits[i]
        alt=m.fit_endpoint(terms,m.TIMES[:,i],w,m.MIDPOINTS[i],model["timing_selection"][i]["scale"],
                           zero_upper=.25,start=coef)
        changed[i]=(terms,alt)
    alter=m.predictions(grids,occ,changed,strong,family,baseline)
    np.testing.assert_allclose(main["scenario_p"],alter["scenario_p"])
    delta=np.abs(main["scenario_median"]-alter["scenario_median"]).max(axis=0)

    poisson=m.fit_strength(w,"poisson")
    amount=m.predict_strength(grids[3][...,:8],poisson,"poisson",baseline)
    nb=m.predict_strength(grids[3][...,:8],strong,family,baseline)
    cell=m.CONDITIONS.index((2,100))

    use=(m.CTYPE==2)&(m.D==100)
    xs=[m.features(m.CTYPE[use],m.CTX[use],m.D[use],m.N[use],s["structure"]) for s in primary]
    insample=m.marginals(m.mix_predict(xs,occ))[:,0]
    left_out=np.full(m.N.shape,np.nan)
    specs=fixed_specs(primary)
    for held in m.HELD_OUT:
        rows=held[use[held]]
        if len(rows):
            train=w.copy()
            train[held]=0
            fit=m.fit_occurrence(train,specs)
            left_out[rows]=m.marginals(m.mix_predict([x[rows] for x,_ in specs],fit))[:,0]
    assert np.isfinite(left_out[use]).all()
    return {
        "equal_distance_paired":paired_equal_distance(),"occurrence_variations":output,
        "zero_timing_check":{"window_upper_original_s":.5,"window_upper_alternative_s":.25,
                             "max_absolute_median_change_s":dict(zip(m.ENDPOINTS,delta))},
        "count_check":{"scenario":"mod 100m 8penguins","nb":nb[cell,1],"poisson":amount[cell,1]},
        "local_validation_mod100":{"experiment_ids":m.DATA.expID[use].tolist(),
                                   "observed":(m.YCODE[use]>0).astype(int),"fit_p":insample,
                                   "leave_track_out_p":left_out[use]},
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    model=json.loads(args.model.read_text(encoding="utf-8"))
    checks=run(model)
    args.output.write_text(json.dumps(checks,default=m.serialize,ensure_ascii=False,indent=2,
                                      allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
