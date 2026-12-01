# Reproduce the included demonstration catalog

Run from the extracted repository root after `uv sync --locked`. Use a fresh
output directory when changing the implementation. The compiler binds its
Python implementation and runtime requirements into instance identities.

```bash
uv run scitmax generate --family all --count 5 --seed 0 --difficulty standard --output science/generated --name science
uv run scitmax generate --family enzyme --pack science/packs/ired.json --count 3 --seed 0 --difficulty standard --output science/generated --name science
uv run scitmax generate --family protein --pack science/packs/hydro.json --count 3 --seed 0 --difficulty standard --output science/generated --name science
uv run scitmax generate --family compound --pack science/packs/biogen_adme.json --count 3 --seed 0 --difficulty standard --output science/generated --name science
uv run scitmax generate --family target --pack science/packs/replogle_target.json --count 3 --seed 0 --difficulty foundation --output science/generated --name science
```

This produces 37 instances in one explicit catalog: 25 simulations and 12
measured replays across four source campaigns. All are training examples.
Measured seeds change the initial visible data, never the underlying outcomes.

Check native schemas without executing containers:

```bash
uv run python scripts/science/validate_harbor.py science/generated --job science/generated/catalogs/science.job.yaml --cwd science/generated
```

Run actual Harbor reference/no-op admission on a Docker-capable machine:

```bash
uv run scitmax admit --config science/generated/catalogs/science.job.yaml --repeats 5 --output science/admission
```

The separate host-only component test is useful during authoring. It uses
real HTTP acquisition and trusted verification, but does not establish
container isolation or count as native Harbor admission:

```bash
uv run python scripts/science/check_references.py --catalog science/generated/catalogs/science.json --output science/component_references.json
```
