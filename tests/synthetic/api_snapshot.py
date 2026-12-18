"""
A snapshot of eregion's public API, and a diff between two snapshots.

The point is to tell an API change from a behaviour change. Paired with the invariant
checks, the two answer different questions and reading them together localises a
regression: API clean but invariants failing means the maths moved under a stable surface;
API changed but invariants clean means a refactor that preserved behaviour.

Members are recorded as *resolved* on each class, not just those defined on it, and only
when they come from eregion itself. Moving a method onto a base class therefore does not
register as a removal, while deleting or renaming it does.

    python -m tests.synthetic.api_snapshot --write tests/baseline/eregion_api.json
    python -m tests.synthetic.api_snapshot --check tests/baseline/eregion_api.json
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import pkgutil
import re
import sys
from pathlib import Path
from typing import Any

PACKAGE = "eregion"
#: Where the committed baseline lives, relative to the repo root.
DEFAULT_BASELINE = Path(__file__).resolve().parents[2] / "tests" / "baseline" / "eregion_api.json"


#: Default values often render through object.__repr__, which embeds the instance's
#: address: `<typer.models.ArgumentInfo object at 0x1148e5400>`. That moves every run, so
#: without scrubbing, 19 signatures here "change" on an untouched tree.
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")

#: numpy renders `NDArray[floating]` expanded in some versions and aliased in others.
#: 2.3.4 gives the long form, 2.5.5 the short one, so the matrix disagrees with itself.
_NDARRAY = re.compile(r"numpy\.ndarray\[tuple\[typing\.Any, \.\.\.\], numpy\.dtype\[([^\[\]]+)\]\]")

#: A callable in a default value renders as its own repr, and that repr is the third
#: party's business: numpy 2.3.4 shows `np.ma.mean` as `<numpy.ma.core._frommethod
#: object>` and 2.5.5 as `<function mean>`. Pinning it makes a dependency upgrade look
#: like an eregion API change. The dict keys around it survive, so adding or dropping a
#: statistic from a `which=` default is still caught.
_CALLABLE = re.compile(
    r"<(?:class |function |built-in function |built-in method |bound method |method )"
    r"[\w.<>]+>|<[\w.]+ object>")


def _scrub(text: str) -> str:
    """
    Remove run-to-run and dependency-version noise from a rendered signature.

    :param text: a signature string.
    :return: the same text with addresses dropped, numpy aliases collapsed and third-party
        object and callable reprs replaced by a placeholder.
    """
    text = _ADDRESS.sub("", text)
    text = _NDARRAY.sub(r"NDArray[\1]", text)
    return _CALLABLE.sub("<opaque>", text)


def _signature(obj: Any) -> str | None:
    """
    A callable's signature as source-form text, or None if it has none to report.

    :param obj: any object.
    :return: the signature string, or None.
    """
    try:
        return _scrub(str(inspect.signature(obj)))
    except (TypeError, ValueError):
        return None


def _defining_module(cls: type, name: str) -> str | None:
    """
    Which class in the MRO actually provides an attribute, as a module name.

    :param cls: the class.
    :param name: attribute name.
    :return: module name of the defining class, or None.
    """
    for base in inspect.getmro(cls):
        if name in vars(base):
            return getattr(base, "__module__", None)
    return None


def _class_entry(cls: type) -> dict[str, Any]:
    """
    One class's public surface: the members reachable on it that eregion defines.

    :param cls: the class.
    :return: {'bases': [...], 'members': {...}, 'fields': {...}}.
    """
    members: dict[str, dict[str, Any]] = {}
    for name in sorted(dir(cls)):
        if name.startswith("_"):
            continue
        origin = _defining_module(cls, name)
        if not origin or not origin.startswith(PACKAGE):
            continue  # pydantic/xarray machinery is not our API to guard
        try:
            attr = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        if isinstance(attr, property):
            kind, sig = "property", None
        elif isinstance(attr, (classmethod, staticmethod)):
            kind, sig = type(attr).__name__, _signature(attr.__func__)
        elif callable(attr):
            kind, sig = "method", _signature(attr)
        else:
            kind, sig = "attribute", None
        members[name] = {"kind": kind, "signature": sig, "defined_in": origin}

    fields: dict[str, dict[str, Any]] = {}
    model_fields = getattr(cls, "model_fields", None)
    if isinstance(model_fields, dict):
        for fname, info in model_fields.items():
            # The alias is what a YAML config writes: CCDOutput exposes `output_slice`
            # as a field but detector configs say `data_slice`.
            fields[fname] = {"annotation": _scrub(str(getattr(info, "annotation", None))),
                             "alias": getattr(info, "alias", None)}

    return {"bases": [f"{b.__module__}.{b.__qualname__}" for b in cls.__bases__],
            "members": members, "fields": fields}


def snapshot() -> dict[str, Any]:
    """
    Walk the package and record its public surface.

    :return: {'package', 'version', 'modules': {name: {'classes', 'functions', 'error'}}}.
    """
    import eregion

    modules: dict[str, Any] = {}
    names = [m.name for m in pkgutil.walk_packages(eregion.__path__, f"{PACKAGE}.")]
    for modname in sorted(set(names) | {PACKAGE}):
        try:
            mod = importlib.import_module(modname)
        except Exception as exc:  # recorded, not raised: a module that stops importing is news
            modules[modname] = {"error": f"{type(exc).__name__}: {exc}", "classes": {}, "functions": {}}
            continue
        classes, functions = {}, {}
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != modname:
                continue
            if inspect.isclass(obj):
                classes[name] = _class_entry(obj)
            elif inspect.isfunction(obj):
                functions[name] = _signature(obj)
        modules[modname] = {"error": None, "classes": dict(sorted(classes.items())),
                            "functions": dict(sorted(functions.items()))}
    return {"package": PACKAGE, "version": getattr(eregion, "__version__", "unknown"),
            "modules": modules}


def _flatten(snap: dict[str, Any]) -> dict[str, str]:
    """
    Flatten a snapshot to {dotted path: description}, which is what the diff compares.
    The version is deliberately left out: it changes on every commit.

    :param snap: a snapshot.
    :return: mapping of path to a comparable description.
    """
    flat: dict[str, str] = {}
    for modname, mod in snap["modules"].items():
        if mod.get("error"):
            flat[f"{modname}!import"] = mod["error"]
        for fname, sig in mod["functions"].items():
            flat[f"{modname}.{fname}"] = f"function{sig or '(?)'}"
        for cname, cls in mod["classes"].items():
            flat[f"{modname}.{cname}"] = "class"
            for mname, m in cls["members"].items():
                flat[f"{modname}.{cname}.{mname}"] = f"{m['kind']}{m['signature'] or ''}"
            for fname, f in cls["fields"].items():
                alias = f" alias={f['alias']}" if f["alias"] else ""
                flat[f"{modname}.{cname}:{fname}"] = f"field {f['annotation']}{alias}"
    return flat


def diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """
    Compare two snapshots.

    :param old: the baseline snapshot.
    :param new: the current snapshot.
    :return: {'removed': {path: was}, 'changed': {path: (was, now)}, 'added': {path: now}}.
    """
    a, b = _flatten(old), _flatten(new)
    removed = {k: a[k] for k in sorted(a.keys() - b.keys())}
    added = {k: b[k] for k in sorted(b.keys() - a.keys())}
    changed = {k: (a[k], b[k]) for k in sorted(a.keys() & b.keys()) if a[k] != b[k]}
    return {"removed": removed, "changed": changed, "added": added}


def format_diff(report: dict[str, Any], show_added: bool = True) -> str:
    """
    Render a diff for a human. Removals and changes are listed in full; additions are
    summarised unless asked for, so that a wave of new names cannot bury a removal.

    :param report: output of `diff`.
    :param show_added: list the added paths too.
    :return: text, empty when nothing differs.
    """
    lines: list[str] = []
    for path, was in report["removed"].items():
        lines.append(f"REMOVED  {path}  (was {was})")
    for path, (was, now) in report["changed"].items():
        lines.append(f"CHANGED  {path}\n             was {was}\n             now {now}")
    if report["added"]:
        if show_added:
            lines += [f"added    {path}  {now}" for path, now in report["added"].items()]
        else:
            lines.append(f"added    {len(report['added'])} new names (pass --show-added to list)")
    return "\n".join(lines)


def load(path: Path) -> dict[str, Any]:
    """
    :param path: a snapshot file.
    :return: the parsed snapshot.
    """
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", metavar="PATH", nargs="?", const=str(DEFAULT_BASELINE),
                   help="write a fresh snapshot (default: the committed baseline)")
    p.add_argument("--check", metavar="PATH", nargs="?", const=str(DEFAULT_BASELINE),
                   help="compare the current API against a snapshot; non-zero on removals or changes")
    p.add_argument("--show-added", action="store_true", help="list added names as well")
    args = p.parse_args(argv)

    current = snapshot()
    if args.write:
        out = Path(args.write)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        flat = _flatten(current)
        print(f"wrote {out} ({len(current['modules'])} modules, {len(flat)} API paths, "
              f"version {current['version']})")
        return 0

    if args.check:
        baseline = Path(args.check)
        if not baseline.exists():
            print(f"no baseline at {baseline}; create one with --write", file=sys.stderr)
            return 2
        report = diff(load(baseline), current)
        text = format_diff(report, show_added=args.show_added)
        if text:
            print(text)
        broke = len(report["removed"]) + len(report["changed"])
        print(f"\n{len(report['removed'])} removed, {len(report['changed'])} changed, "
              f"{len(report['added'])} added")
        return 1 if broke else 0

    print(json.dumps(current, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
