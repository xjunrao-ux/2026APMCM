"""Run the current two-stage playback model for Question 3."""
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
from uuid import uuid4

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import pandas as pd

DATA = next(Path(__file__).resolve().parents[1].glob("*/date/Data02_AfricanPenguins_playbacks_data.csv"))


def support(d,meta):
    out=meta.copy()
    records=[]
    for row in out.itertuples():
        cells=d[d.CallType.eq(row.CallType)]
        if row.Context!="standardized":
            cells=cells[cells.Context.eq(row.Context)]
        exact=cells[cells.Distance.eq(row.Distance)&cells.Npenguins.eq(row.Npenguins)]
        at_d=cells[cells.Distance.eq(row.Distance)]
        h=row.behavior
        status="No matching playback" if exact.empty else ("No response observed" if exact[h+"YesNo"].sum()==0 else "Response observed")
        observed=exact.loc[exact[h+"YesNo"]==1,h+"Latency"]
        ranges=cells.groupby("Context").Distance.agg(["min","max"])
        outside=((ranges["min"]>row.Distance)|(ranges["max"]<row.Distance)).any()
        records.append([len(exact),exact[h+"YesNo"].sum(),status,observed.median(),len(at_d),at_d[h+"YesNo"].sum(),
                        cells[h+"YesNo"].sum(),outside])
    cols=["n_exact","events_exact","observed_status","observed_median_if_event_s","n_at_distance_any_size","events_at_distance_any_size",
          "events_in_call_context_all_distances","outside_distance_range"]
    return pd.concat([out.reset_index(drop=True),pd.DataFrame(records,columns=cols)],axis=1)


@contextmanager
def staged_results(destination, prefix):
    """Create a staging folder with the same inherited access as the results."""
    destination.mkdir(exist_ok=True)
    parent = destination.resolve()
    work = parent / (prefix + uuid4().hex)
    work.mkdir()
    try:
        yield work
    finally:
        shutil.rmtree(work)


def publish_results(work,destination):
    files=list(work.iterdir())
    previous=work/"previous"
    previous.mkdir()
    for source in files:
        target=destination/source.name
        if target.exists():
            shutil.copy2(target,previous/source.name)
    updated=[]
    try:
        for source in files:
            target=source.replace(destination/source.name)
            updated.append(target)
    except OSError:
        for target in reversed(updated):
            backup=previous/target.name
            if backup.exists():
                backup.replace(target)
            else:
                target.unlink()
        raise


if __name__ == "__main__":
    from run_q3_team import cli

    cli()
