"""Descriptive summaries and paired cluster bootstrap for the additional study.

Seeds are averaged within instances, then instances within independent parent
clusters. Intervals resample clusters, never length variants or search seeds.
They are pointwise descriptive intervals, without multiplicity adjustment.
"""
import random


def cluster_interval(values,replicates,seed):
    values=list(values)
    if len(values)<2: return None,None
    rng=random.Random(seed)
    numeric=[float(v) for v in values]
    draws=sorted(sum(rng.choice(numeric) for _ in numeric)/len(numeric) for _ in range(replicates))
    return draws[int(.025*(replicates-1))],draws[int(.975*(replicates-1))]

