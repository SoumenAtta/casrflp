"""Resumable publication studies with frozen inputs and per-layout evidence."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction as F
from pathlib import Path
import csv
import hashlib
import json
import shutil
import time

from casrflp.exact import solve_budgets, solve_exact
from casrflp.model import Instance, evaluate, lower_bounds, sha256
from casrflp.runner import environment, verified_evaluate, write_csv, write_json
from .data import ROOT, paths, read_inventory, seed_for
from .recursion import construct, standard_specs
from .search import improve

STUDIES=("robustness","benchmarks")


def safe_output(destination):
    destination=Path(destination).resolve()
    protected=[ROOT/"results/observations",ROOT/"results/checks",ROOT/"data"]
    if any(destination==p or p in destination.parents or destination in p.parents for p in protected):
        raise ValueError("Protected output location")
    return destination


def load_config(path):
    config=json.loads(Path(path).read_text(),parse_float=str)
    if config.get("objectives") != ["quadratic"]:
        raise ValueError("The short-paper protocol compares search methods on the quadratic objective")
    if not config["search"]["seeds"] or len(set(config["search"]["seeds"]))!=len(config["search"]["seeds"]):
        raise ValueError("Search seeds must be nonempty and distinct")
    for key in ["max_evaluations","restarts"]:
        if config["search"][key]<1: raise ValueError("Invalid search budget")
    return config


def source_files():
    return sorted([ROOT/"paper.py",ROOT/"Makefile"]+list((ROOT/"ejor").glob("*.py"))+
                  list((ROOT/"casrflp").glob("*.py"))+list((ROOT/"cpp").glob("*.cpp")))


def identity(config_path,config):
    result={"config_sha256":sha256(config_path),
            "inventory_sha256":sha256(paths(config)/"inventory.csv"),
            "sources":{str(p.relative_to(ROOT)):sha256(p) for p in source_files()},
            "binaries":{str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/"bin/exact_dp",ROOT/"bin/local_search"]}}
    return result


def select(config,study,limit=None,max_n=None,names=None):
    if study not in STUDIES: raise ValueError("Invalid study")
    if limit is not None and limit<1: raise ValueError("Instance limit must be positive")
    rows=[r for r in read_inventory(config) if study in r["studies"].split(";") and
          (max_n is None or int(r["n"])<=max_n) and (not names or r["name"] in names)]
    if names and set(names)!={r["name"] for r in rows}:
        raise ValueError("Some requested names are absent from the selected study/size range")
    if limit is not None: rows=rows[:limit]
    if not rows: raise ValueError("No instances selected")
    return rows


def budget_seconds(config,n):
    for item in sorted(config["search"]["budgets"],key=lambda x:x["max_n"]):
        if n<=item["max_n"]: return float(item["seconds"])
    raise ValueError("No search budget for this instance size")


def plan(config):
    rows=read_inventory(config); out={}
    for study in STUDIES:
        selected=[r for r in rows if study in r["studies"].split(";")]
        out[study]={"instances":len(selected),"clusters":len({r["cluster_id"] for r in selected}),
            "by_size":dict(Counter(int(r["n"]) for r in selected)),
            "exact_reference_eligible":sum(int(r["n"])<=config["exact"]["max_n"] for r in selected),
            "pareto_eligible":sum(int(r["n"])<=config["budgets"]["max_n"] for r in selected)}
        calls = len(selected) * len(config["search"]["seeds"]) * 3
        allocated = sum(budget_seconds(config, int(r["n"])) for r in selected) * len(config["search"]["seeds"]) * 3
        out[study].update(search_calls=calls, allocated_search_seconds=allocated,
            note="Allocation excludes exact solves, diagnostics, input/output and common reference preparation.")
    return out


def run_instance(instance,row,config,study):
    started=time.perf_counter()
    specs = standard_specs()
    settings = config["recursive"]
    constructions={}
    for spec in specs:
        constructions[spec["name"]]=construct(instance,spec,
            seed_for(config["seed"],instance.name,"separator"),
            restarts=settings["separator_restarts"],
            exact_max_n=settings.get("exact_max_n",settings.get("max_n",12)),
            diagnostic_max_n=settings["diagnostic_max_n"])
    lex = solve_exact(instance, lexicographic=True, **config["exact"])
    quadratic = solve_exact(instance, a=0, b=1, **config["exact"])
    deterministic=[tuple(range(instance.n)),tuple(sorted(range(instance.n),key=lambda v:(instance.degree[v],v))),
                   tuple(sorted(range(instance.n),key=lambda v:(-instance.degree[v],v)))]
    deterministic += [tuple(c["permutation"]) for c in constructions.values()]
    if lex["certified"]:
        anchor=tuple(lex["permutation"]); anchor_search=None
    else:
        initial=min(deterministic,key=lambda p:(evaluate(instance,p)["c1"],evaluate(instance,p)["c2"],p))
        anchor_search=improve(instance,initial,F(1),F(0),seed_for(config["seed"],instance.name,"anchor"),
            budget_seconds(config,instance.n),config["search"]["max_evaluations"],config["search"]["restarts"])
        anchor=tuple(anchor_search["permutation"])
    anchor_metrics=verified_evaluate(instance,anchor)
    qref=anchor_metrics["c2"]/anchor_metrics["c1"] if anchor_metrics["c1"] else F(1)
    coefficients = {"quadratic": (F(0), F(1))}
    refs = {"classical": lex, "quadratic": quadratic}
    bounds=lower_bounds(instance)
    records=[]; searches=[]
    def add(method,objective,permutation,seed="",search=None,construction_seconds=0):
        a,b=coefficients[objective]
        metrics=verified_evaluate(instance,permutation)
        value=a*metrics["c1"]+b*metrics["c2"]
        ref=refs[objective]
        opt=a*ref["metrics"]["c1"]+b*ref["metrics"]["c2"] if ref["certified"] else None
        if opt is not None: assert value>=opt
        spec=constructions[method]["spec"] if method in constructions else {}
        record={k:row[k] for k in ["name","n","cluster_id","pair_id","profile","assignment","source_kind","family","length_ratio","max_length_share"]}
        record["flow_source"]=("generated_synthetic" if row["family"]=="synthetic" else "generated_benchmark_derived") if row["source_kind"]=="generated" else row["source_kind"]
        record.update(study=study,method=method,objective=objective,seed=seed,a=str(a),b=str(b),q_ref=str(qref),
            c1=str(metrics["c1"]),c2=str(metrics["c2"]),peak=str(metrics["peak"]),value=str(value),
            opt1=str(lex["metrics"]["c1"]) if lex["certified"] else "",
            opt2=str(quadratic["metrics"]["c2"]) if quadratic["certified"] else "",
            optimum=str(opt) if opt is not None else "",reference_status=ref["status"],
            objective_ratio=str(value/opt) if opt else "",
            c1_ratio=str(metrics["c1"]/lex["metrics"]["c1"]) if lex["certified"] else "",
            c2_ratio=str(metrics["c2"]/quadratic["metrics"]["c2"]) if quadratic["certified"] else "",
            value_over_lower_bound=str(value/(a*bounds["c1"]+b*bounds["c2"])) if a*bounds["c1"]+b*bounds["c2"] else "",
            classical_reference_certified=lex["certified"],construction_seconds=construction_seconds,
            search_seconds=search.get("search_seconds",0) if search else 0,
            process_wall_seconds=search.get("process_wall_seconds",0) if search else 0,
            search_evaluations=search.get("evaluations",0) if search else 0,
            termination=search.get("termination","") if search else "",
            charged_algorithm_seconds=construction_seconds+(search.get("search_seconds",0) if search else 0),
            budget_seconds=budget_seconds(config,instance.n) if search else "",**spec)
        # The factor's name must not replace the instance identifier.
        record["name"]=instance.name
        records.append(record)
        return metrics
    for objective in config["objectives"]:
        add("classical_reference",objective,anchor)
        for name,c in constructions.items():
            add(name,objective,c["permutation"],construction_seconds=c["construction_seconds"])
        a,b=coefficients[objective]
        # The standalone baseline receives no exact solution, recursive layout,
        # or separately optimized classical anchor as an uncharged head start.
        baseline_initial=min(deterministic[:3],key=lambda p:(a*evaluate(instance,p)["c1"]+b*evaluate(instance,p)["c2"],p))
        for seed in config["search"]["seeds"]:
            for name in ["CBRA","LBRA","multistart"]:
                cost=constructions[name]["construction_seconds"] if name in constructions else 0
                initial=constructions[name]["permutation"] if name in constructions else baseline_initial
                remaining=budget_seconds(config,instance.n)-cost
                if remaining>0:
                    search=improve(instance,initial,a,b,seed,remaining,
                        config["search"]["max_evaluations"],config["search"]["restarts"])
                else:
                    search=dict(permutation=initial,termination="construction_exhausted_budget",
                                search_seconds=0,process_wall_seconds=0,evaluations=0)
                method=name+"_LS" if name!="multistart" else name
                add(method,objective,search["permutation"],seed,search,cost)
                searches.append(dict(method=method,objective=objective,seed=seed,**search))
    budget_options=dict(config["budgets"]); fractions=budget_options.pop("fractions")
    if lex["certified"]:
        budget=solve_budgets(instance,lex["metrics"]["c1"],fractions,**budget_options)
    else:
        budget=dict(status="classical_optimum_unavailable",certified=False,solutions=[])
    # All saved permutations, including exact and budget references, are checked.
    for ref in refs.values():
        if ref.get("certified"): verified_evaluate(instance,ref["permutation"])
    for solution in budget["solutions"]:
        metrics=verified_evaluate(instance,solution["permutation"])
        assert metrics["c1"] <= lex["metrics"]["c1"]*(1+F(solution["budget"]))
    return dict(schema="ejor-study-1",study=study,instance=instance.name,input=row,
        references=refs,anchor=dict(permutation=anchor,metrics=anchor_metrics,
        q_ref=qref,certified_classical=lex["certified"],preparation_search=anchor_search),
        constructions=constructions,searches=searches,runs=records,budget_evidence=budget,requested_budgets=fractions,
        wall_seconds=time.perf_counter()-started)


def aggregates(destination):
    rows=[]; diagnostics=[]; budgets=[]; permutations=[]; construction_rows=[]
    checksums=json.loads((destination/"evidence_checksums.json").read_text())
    for name in sorted(checksums):
        path=destination/"evidence"/(name+".json")
        assert sha256(path)==checksums[name]
        doc=json.loads(path.read_text()); rows+=doc["runs"]
        for name,c in doc["constructions"].items():
            construction_rows.append(dict(instance=doc["instance"],method=name,
                wall_seconds=c["wall_seconds"],diagnostic_seconds=c["diagnostic_seconds"],
                construction_seconds=c["construction_seconds"],max_depth=c["max_depth"],
                max_light_depth=c["max_light_depth"]))
            permutations.append(dict(instance=doc["instance"],method=name,objective="construction",seed="",permutation=c["permutation"]))
            for node in c["nodes"]:
                if node["kind"]!="leaf":
                    diagnostics.append(dict(instance=doc["instance"],method=name,node=node["id"],
                        size=len(node["vertices"]),kind=node["kind"],capacity=node["capacity"],
                        balanced=node["balanced"],exact_capacity=node.get("exact_capacity",""),
                        capacity_ratio=node.get("capacity_ratio",""),capacity_excess=node.get("capacity_excess",""),
                        zero_optimum_positive_capacity=node.get("zero_optimum_positive_capacity",False)))
        for search in doc["searches"]:
            permutations.append(dict(instance=doc["instance"],method=search["method"],objective=search["objective"],
                                     seed=search["seed"],permutation=search["permutation"]))
        for refname,ref in doc["references"].items():
            if ref.get("certified"):
                permutations.append(dict(instance=doc["instance"],method="exact_reference",objective=refname,seed="",permutation=ref["permutation"]))
        solutions={F(s["budget"]):s for s in doc["budget_evidence"]["solutions"]}
        for fraction in doc["requested_budgets"]:
            sol=solutions.get(F(fraction))
            if sol is None:
                budgets.append(dict(instance=doc["instance"],cluster_id=doc["input"]["cluster_id"],budget=fraction,
                    status=doc["budget_evidence"]["status"],certified=False))
                continue
            metrics=sol["metrics"]; reference=doc["anchor"]["metrics"]
            budgets.append(dict(instance=doc["instance"],cluster_id=doc["input"]["cluster_id"],budget=sol["budget"],
                c1=metrics["c1"],c2=metrics["c2"],peak=metrics["peak"],
                c2_reduction=str(1-F(metrics["c2"])/F(reference["c2"])),
                c1_increase=str(F(metrics["c1"])/F(reference["c1"])-1),status="optimal",certified=True))
            permutations.append(dict(instance=doc["instance"],method="exact_budget",objective=sol["budget"],seed="",permutation=sol["permutation"]))
    write_csv(destination/"runs.csv",rows)
    write_csv(destination/"separator_diagnostics.csv",diagnostics)
    write_csv(destination/"constructions.csv",construction_rows)
    if budgets: write_csv(destination/"tradeoffs.csv",budgets)
    temp=destination/"permutations.jsonl.tmp"
    with temp.open("w") as f:
        for row in permutations: f.write(json.dumps(row,sort_keys=True)+"\n")
    temp.replace(destination/"permutations.jsonl")
    return dict(observations=len(rows),diagnostics=len(diagnostics),budget_rows=len(budgets),
                budget_solutions=sum(r["certified"] for r in budgets),permutations=len(permutations))


def execute(config_path,study,output=None,resume=False,limit=None,max_n=None,names=None):
    config=load_config(config_path)
    rows=select(config,study,limit,max_n,names)
    destination=safe_output(output if output else ROOT/config["output"]/study)
    destination.mkdir(parents=True,exist_ok=True)
    if destination.is_symlink(): raise ValueError("Symlink output location refused")
    lock=destination/".running"
    try: descriptor=lock.open("x")
    except FileExistsError: raise ValueError("Run lock exists; inspect the running process before removing it")
    descriptor.close()
    try:
        ident=identity(config_path,config)
        ident.update(study=study,selected_inputs={r["name"]:r["sha256"] for r in rows})
        manifest_path=destination/"run_manifest.json"
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            if not resume: raise ValueError("Output exists; use --resume or a separate --output")
            if manifest["identity"]!=ident: raise ValueError("Resume refused: programs, protocol, binary or inputs changed")
        else:
            manifest=dict(identity=ident,config=config,environment=environment(),started_utc=datetime.now(timezone.utc).isoformat(),
                selection=dict(limit=limit,max_n=max_n,names=names),
                timing_note="Search budget charges construction plus C++ search; diagnostics and common anchor preparation are separate. Python/process verification overhead is reported separately.",
                stopping_note="Wall time, evaluated-neighbor count, and restart caps all apply; wall-clock stopping can change exact trajectories across executions.")
            write_json(manifest_path,manifest)
            write_json(destination/"output_plan.json",dict(
                required=["run_manifest.json","output_plan.json","snapshot/","evidence/","evidence_checksums.json",
                    "runs.csv","constructions.csv","separator_diagnostics.csv","tradeoffs.csv","permutations.jsonl",
                    "completion.json","failures.json","validation.json","output_checksums.json"],
                console="console.log is captured by paper.py; excluded from sealed checksums because it remains open during execution.",
                analysis="The separate report command writes analysis/; it never changes the sealed scientific run outputs."))
            for source in source_files()+[Path(config_path).resolve(),ROOT/"bin/exact_dp",ROOT/"bin/local_search",paths(config)/"inventory.csv"]:
                relative=source.relative_to(ROOT) if source.is_relative_to(ROOT) else Path("external_config")/source.name
                target=destination/"snapshot"/relative
                target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target)
        (destination/"evidence").mkdir(exist_ok=True)
        failures=[]
        previous=json.loads((destination/"evidence_checksums.json").read_text()) if (destination/"evidence_checksums.json").exists() else {}
        checksums={r["name"]:previous[r["name"]] for r in rows if r["name"] in previous and
            (destination/"evidence"/(r["name"]+".json")).exists() and
            sha256(destination/"evidence"/(r["name"]+".json"))==previous[r["name"]]}
        for index,row in enumerate(rows,1):
            path=ROOT/row["path"]
            if sha256(path)!=row["sha256"]: raise ValueError("Input checksum mismatch")
            target=destination/"snapshot"/row["path"]
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists(): shutil.copy2(path,target)
            if sha256(target)!=row["sha256"]: raise ValueError("Snapshot input mismatch")
            evidence=destination/"evidence"/(row["name"]+".json")
            if resume and evidence.exists() and previous.get(row["name"])==sha256(evidence):
                doc=json.loads(evidence.read_text())
                if doc["input"]["sha256"]!=row["sha256"]: raise ValueError("Evidence input mismatch")
            else:
                try:
                    doc=run_instance(Instance.load(path),row,config,study)
                    write_json(evidence,doc)
                except Exception as error:
                    failures.append(dict(instance=row["name"],error=repr(error)))
                    print(f"[{index}/{len(rows)}] FAILED {row['name']}: {error}",flush=True)
                    continue
            checksums[row["name"]]=sha256(evidence)
            write_json(destination/"evidence_checksums.json",checksums)
            print(f"[{index}/{len(rows)}] {row['name']} ({doc['wall_seconds']:.3f}s)",flush=True)
        counts=aggregates(destination)
        completion=dict(selected=len(rows),completed=len(checksums),failed=len(failures),**counts)
        write_json(destination/"failures.json",failures)
        write_json(destination/"completion.json",completion)
        if failures: return completion
        validation=validate(destination)
        write_json(destination/"validation.json",validation)
        files=[p for p in destination.rglob("*") if p.is_file() and "analysis" not in p.relative_to(destination).parts
               and p.name not in {"output_checksums.json",".running","console.log"}]
        write_json(destination/"output_checksums.json",[{"file":str(p.relative_to(destination)),"sha256":sha256(p)} for p in sorted(files)])
        return completion
    finally: lock.unlink(missing_ok=True)


def validate(destination):
    destination=Path(destination)
    checksums=json.loads((destination/"evidence_checksums.json").read_text())
    checked=0; observations=0; saved_rows=[]
    manifest=json.loads((destination/"run_manifest.json").read_text())
    expected=manifest["identity"]["selected_inputs"]
    assert set(checksums)==set(expected),"Missing selected evidence"
    for name,digest in checksums.items():
        path=destination/"evidence"/(name+".json")
        assert sha256(path)==digest,"Evidence checksum mismatch"
        doc=json.loads(path.read_text()); row=doc["input"]
        assert row["sha256"]==expected[name]
        assert sha256(ROOT/row["path"])==row["sha256"]
        instance=Instance.load(ROOT/row["path"])
        layouts={}
        for method,c in doc["constructions"].items():
            layouts[method,"",""]=c["permutation"]
            for node in c["nodes"]:
                if node["kind"]=="leaf": continue
                actual=sum(instance.weights[i][j] for i in node["side"] for j in node["vertices"] if j not in set(node["side"]))
                assert actual==node["capacity"]
                if "exact_capacity" in node: assert node["capacity"]>=node["exact_capacity"]
        layouts["classical_reference","",""]=doc["anchor"]["permutation"]
        for s in doc["searches"]: layouts[s["method"],s["objective"],str(s["seed"])]=s["permutation"]
        for record in doc["runs"]:
            key=(record["method"],record["objective"],str(record["seed"]))
            p=layouts.get(key,layouts.get((record["method"],"","")))
            assert p is not None
            metrics=verified_evaluate(instance,p)
            assert str(metrics["c1"])==record["c1"] and str(metrics["c2"])==record["c2"]
            assert str(metrics["peak"])==record["peak"]
            value=F(record["a"])*metrics["c1"]+F(record["b"])*metrics["c2"]
            assert str(value)==record["value"]
            if record["optimum"]: assert value>=F(record["optimum"])
            if record["c1_ratio"]: assert F(record["c1_ratio"])==metrics["c1"]/F(record["opt1"])
            if record["c2_ratio"]: assert F(record["c2_ratio"])==metrics["c2"]/F(record["opt2"])
            if record["objective_ratio"]: assert F(record["objective_ratio"])==value/F(record["optimum"])
            observations+=1
            saved_rows.append(record)
        for r in doc["references"].values():
            if r.get("certified"): verified_evaluate(instance,r["permutation"])
        for s in doc["budget_evidence"]["solutions"]:
            metrics=verified_evaluate(instance,s["permutation"])
            assert metrics["c1"]<=F(doc["references"]["classical"]["metrics"]["c1"])*(1+F(s["budget"]))
            assert metrics["c2"]<=F(doc["anchor"]["metrics"]["c2"])
        checked+=1
    with (destination/"runs.csv").open() as f: csv_rows=list(csv.DictReader(f))
    assert len(csv_rows)==observations,"CSV observation count mismatch"
    key=lambda r:(r["name"],r["method"],r["objective"],str(r["seed"]))
    lookup={key(r):r for r in saved_rows}
    assert len(lookup)==len(saved_rows),"Duplicate observations"
    for row in csv_rows:
        original=lookup[key(row)]
        for field in ["c1","c2","peak","value","optimum","c1_ratio","c2_ratio","objective_ratio"]:
            assert row[field]==original[field],"CSV/evidence mismatch"
    with (destination/"permutations.jsonl").open() as f:
        saved_permutations=[json.loads(line) for line in f]
    assert saved_permutations,"Missing permutation export"
    return dict(checked_instances=checked,recomputed_observations=observations,failures=[])
