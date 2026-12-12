"""Prepare the fixed inputs for the computational study."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import shutil

from casrflp.data import induced_connected, random_connected
from casrflp.model import Instance, sha256
from casrflp.runner import write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str,parts)).encode()).digest()[:8],"big")


def paths(config):
    name=config["protocol_id"]
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
        raise ValueError("Use a simple lowercase protocol identifier")
    return ROOT/"data/ejor"/name


def read_inventory(config):
    with (paths(config)/"inventory.csv").open() as f:
        return list(csv.DictReader(f))


def profile_values(n, profile, seed):
    rng=random.Random(seed)
    if profile=="uniform": return [F(1)]*n
    if profile.startswith("rank_"):
        R=int(profile.split("_")[1])
        if R<1: raise ValueError("Invalid rank ratio")
        return [F(n-1+(R-1)*i,n-1) for i in range(n)]
    if profile.startswith("dominance_"):
        d=F(profile.split("_")[1])
        if not F(1,n)<=d<1: raise ValueError("Infeasible dominant length share")
        return [F(1)]*(n-1)+[d*(n-1)/(1-d)]
    if profile=="lognormal":
        return [F(max(1,min(1000000,round(1000*math.exp(rng.gauss(0,1.5)))))) for _ in range(n)]
    if profile=="pareto":
        return [F(max(1,min(1000000,round(100*(1-rng.random())**(-F(2,3)))))) for _ in range(n)]
    raise ValueError("Unknown length profile: "+profile)


def rank_correlation(lengths,degrees):
    def ranks(values):
        result=[F(0)]*len(values)
        order=sorted(range(len(values)),key=lambda i:values[i])
        lo=0
        while lo<len(order):
            hi=lo+1
            while hi<len(order) and values[order[hi]]==values[order[lo]]: hi+=1
            for i in order[lo:hi]: result[i]=F(lo+hi-1,2)
            lo=hi
        return result
    x,y=ranks(lengths),ranks(degrees)
    center=F(len(x)-1,2)
    xx=sum((v-center)**2 for v in x); yy=sum((v-center)**2 for v in y)
    return float(sum((a-center)*(b-center) for a,b in zip(x,y)))/math.sqrt(float(xx*yy)) if xx*yy else None


def profiled(base,profile,assignment,seed,cluster):
    values=sorted(profile_values(base.n,profile,seed))
    order=sorted(range(base.n),key=lambda i:(base.degree[i],i))
    if assignment=="negative": order.reverse()
    elif assignment=="random": random.Random(seed_for(seed,"assignment")).shuffle(order)
    elif assignment!="positive": raise ValueError("Invalid assignment")
    lengths=[F(0)]*base.n
    for i,value in zip(order,values): lengths[i]=value*base.n/sum(values)
    tag=profile.replace("/","of")
    name="ejor_"+base.name+"__"+tag+"__"+assignment
    meta={**base.metadata,"kind":"ejor_generated","profile":profile,"assignment":assignment,
          "pair_id":base.name,"cluster_id":cluster,"generator_seed":seed,
          "normalization":"exact total length n; flow weights unchanged",
          "length_quantization":"lognormal: round(1000 exp(N(0,1.5^2))); Pareto: round(100 U^(-2/3)); clip integers to [1,10^6]",
          "observed_length_degree_spearman":rank_correlation(lengths,base.degree)}
    return Instance.from_values(name,lengths,
        [[w*base.flow_unit for w in row] for row in base.weights],meta)


def prepare(config,config_path):
    destination=paths(config)
    destination.mkdir(parents=True,exist_ok=True)
    identity={"protocol_sha256":sha256(config_path),"legacy_inventory_sha256":sha256(ROOT/"data/inventory.csv")}
    freeze=destination/"preparation.json"
    if freeze.exists():
        old=json.loads(freeze.read_text())
        if any(old[k]!=v for k,v in identity.items()):
            raise ValueError("Prepared protocol differs; choose a new protocol_id")
        inventory=destination/"inventory.csv"
        if sha256(inventory)!=old["inventory_sha256"]:
            raise ValueError("Prepared inventory changed; restore it from the run snapshot")
        with inventory.open() as f:
            existing=list(csv.DictReader(f))
        for row in existing:
            if sha256(ROOT/row["path"])!=row["sha256"]:
                raise ValueError("Prepared input changed: "+row["name"])
        # Idempotent preparation never overwrites existing, frozen input files.
        if "generator_sources" not in old:
            old["generator_sources"]=snapshot_generator(destination)
            write_json(freeze,old)
        return old
    with (ROOT/"data/inventory.csv").open() as f: legacy=list(csv.DictReader(f))
    rows=[]
    def record(instance,path,studies,cluster,pair,profile,assignment,source_kind):
        rows.append(dict(name=instance.name,path=str(path.relative_to(ROOT)),sha256=sha256(path),
            n=instance.n,studies=";".join(studies),cluster_id=cluster,pair_id=pair,
            profile=profile,assignment=assignment,source_kind=source_kind,
            family=instance.metadata.get("family","synthetic"),
            length_ratio=str(F(max(instance.lengths),min(instance.lengths))),
            max_length_share=str(F(max(instance.lengths),sum(instance.lengths))),
            total_length=str(sum(instance.lengths)*instance.length_unit)))
    for row in legacy:
        if row["kind"] not in {"benchmark", "benchmark_adapted"}:
            continue
        studies = ["benchmarks"] if row["kind"] == "benchmark" else []
        path=ROOT/row["path"]
        if sha256(path)!=row["sha256"]: raise ValueError("Benchmark data checksum mismatch")
        cluster=row["parent_block"] or row["parent_name"] or row["paired_block"]
        # The existing inventory was audited and is hash-checked above. Read
        # physical lengths here without repeatedly rescaling large matrices.
        document=json.loads(path.read_text(),parse_float=str)
        lengths=list(map(F,document["lengths"]))
        rows.append(dict(name=row["name"],path=row["path"],sha256=row["sha256"],n=int(row["n"]),
            studies=";".join(studies),cluster_id=cluster,pair_id=row["paired_block"],
            profile="legacy",assignment="legacy",source_kind=row["kind"],family=row["family"],
            length_ratio=row["length_ratio"],max_length_share=str(max(lengths)/sum(lengths)),
            total_length=row["total_length"]))
    spec=config["data"]
    bases=[]
    for n in spec["sizes"]:
        for density in spec["additional_edge_probabilities"]:
            for replicate in range(spec["independent_graphs_per_cell"]):
                seed=seed_for(config["seed"],"graph",n,density,replicate)
                base=random_connected(n,float(density),seed)
                bases.append((base,base.name))
    parents=sorted((r for r in legacy if r["kind"]=="benchmark" and r["family"] in spec["parent_families"]),key=lambda r:r["name"])
    for row in parents:
        parent=Instance.load(ROOT/row["path"])
        for n in spec["derived_sizes"]:
            if n<=parent.n:
                base=induced_connected(parent,n,seed_for(config["seed"],"induced",parent.name))
                bases.append((base,parent.name))
    for base,cluster in bases:
        profiles=spec["derived_profiles"] if base.metadata.get("kind")=="benchmark_derived" else spec["profiles"]
        for profile in profiles:
            for assignment in (["random"] if profile=="uniform" else spec["assignments"]):
                instance=profiled(base,profile,assignment,seed_for(config["seed"],base.name,profile),cluster)
                path=destination/"instances"/(instance.name+".json")
                instance.save(path)
                record(instance,path,["robustness"],cluster,base.name,profile,assignment,"generated")
    rows.sort(key=lambda r:r["name"])
    if len({r["name"] for r in rows})!=len(rows): raise ValueError("Duplicate instance names")
    write_csv(destination/"inventory.csv",rows)
    summary={**identity,"protocol":config,"instances":len(rows),
             "study_counts":dict(Counter(s for r in rows for s in r["studies"].split(";"))),
             "independent_random_graphs":sum(c==b.name for b,c in bases),
             "benchmark_parents":len(parents),"inventory_sha256":sha256(destination/"inventory.csv"),
             "generation_note":"Rank-adapted benchmarks are supplied for the separator certificates."}
    summary["generator_sources"]=snapshot_generator(destination)
    write_json(freeze,summary)
    return summary


def snapshot_generator(destination):
    sources=[Path(__file__),ROOT/"casrflp/data.py",ROOT/"casrflp/model.py"]
    records={}
    for source in sources:
        relative=source.relative_to(ROOT)
        target=destination/"generator_snapshot"/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        records[str(relative)]=sha256(target)
    return records


def audit(config):
    rows=read_inventory(config); signatures={}; failures=[]; disconnected_legacy=[]
    for row in rows:
        path=ROOT/row["path"]
        if sha256(path)!=row["sha256"]: failures.append(row["name"]+": checksum"); continue
        obj=Instance.load(path)
        if not obj.connected:
            if row["source_kind"]=="generated": failures.append(row["name"]+": generated graph disconnected")
            else: disconnected_legacy.append(row["name"])
        if str(F(max(obj.lengths),sum(obj.lengths)))!=row["max_length_share"]:
            failures.append(row["name"]+": concentration")
        if row["source_kind"]=="generated":
            if sum(obj.lengths)*obj.length_unit!=obj.n: failures.append(row["name"]+": normalization")
            signature=hashlib.sha256(repr((obj.weights,obj.flow_unit)).encode()).hexdigest()
            previous=signatures.setdefault(row["pair_id"],signature)
            if previous!=signature: failures.append(row["name"]+": changed paired flows")
    return dict(checked=len(rows),disconnected_original_or_adapted=disconnected_legacy,failures=failures)
