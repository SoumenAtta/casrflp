#!/usr/bin/env python3
"""Retrieve and prepare the OptSICOM inputs used in the paper."""

import argparse
import json

from casrflp.data import fetch, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "prepare"))
    args = parser.parse_args()
    operation = fetch if args.command == "fetch" else prepare
    print(json.dumps(operation(), indent=2))


if __name__ == "__main__":
    main()
