"""The structure that CONTRIBUTING.md describes: no module imports itself through others, and the program loads no
package that it does not name as a dependency."""

import ast
import subprocess
import sys
from pathlib import Path

import ultrasound_deidentification

PACKAGE = Path(ultrasound_deidentification.__file__).parent
# The names that the README, the command line and programs of users import. Moving one breaks them
PUBLIC = {
    "config": ["Fan"],
    "deidentify": ["load_files", "load_in_background", "check_folder", "Session", "Summary"],
    "privacy_check": ["find_patient_details", "field_report"],
    "app": ["run", "Page", "Server"],
}
# What every installation has. Anything else would be a new dependency of all users
PACKAGES = {"PIL", "cv2", "nibabel", "numpy", "pydicom"}
# Asked for only where it is there: for the folder window of the system, for an NVIDIA graphics card, and for a faster
# search on Linux and Windows
ONLY_IF_THERE = {"tkinter", "onnxruntime", "openvino"}


def imports_of(path: Path) -> set[str]:
    """The modules of the package that a module imports, at its top or inside a function. Not those for type hints."""
    tree, found = ast.parse(path.read_text(encoding="utf-8")), set()
    for_hints = {
        id(node)
        for block in tree.body
        if isinstance(block, ast.If) and "TYPE_CHECKING" in ast.unparse(block.test)
        for node in ast.walk(block)
    }
    for node in ast.walk(tree):
        if id(node) in for_hints or not isinstance(node, ast.Import | ast.ImportFrom):
            continue
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif node.level == 0 and node.module:
            found |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
    return {name for name in found if name in MODULES}


MODULES = {
    ".".join(("ultrasound_deidentification", *path.relative_to(PACKAGE).with_suffix("").parts)).removesuffix(
        ".__init__"
    ): path
    for path in PACKAGE.rglob("*.py")
}


def test_no_module_imports_itself_through_others():
    graph = {name: imports_of(path) - {name} for name, path in MODULES.items()}
    # A package is imported before its modules, and the app's own package only names its server
    done: set[str] = set()

    def visit(name: str, way: tuple[str, ...]) -> None:
        assert name not in way, f"import cycle: {' -> '.join((*way[way.index(name) :], name))}"
        if name not in done:
            for other in sorted(graph[name]):
                visit(other, (*way, name))
            done.add(name)

    for name in sorted(graph):
        visit(name, ())


def test_the_program_needs_only_the_packages_it_names():
    from_others = set()
    for path in MODULES.values():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                from_others |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                from_others.add(node.module.split(".")[0])
    assert from_others - set(sys.stdlib_module_names) - {"ultrasound_deidentification"} - ONLY_IF_THERE == PACKAGES


def test_large_packages_stay_closed_also_if_they_are_installed():
    """The same while it runs: nothing loads PyTorch, MONAI, pandas, matplotlib or IPython."""
    code = (
        f"import sys, {', '.join(name for name in sorted(MODULES) if not name.endswith('__main__'))}; "
        "print([name for name in ('torch', 'monai', 'pandas', 'matplotlib', 'IPython') if name in sys.modules])"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout == "[]\n"


def test_the_settings_import_no_other_module_of_the_package():
    assert not imports_of(MODULES["ultrasound_deidentification.config"])


def test_the_public_names_are_where_the_documentation_says():
    missing = []
    for module, names in PUBLIC.items():
        tree, defined = ast.parse(MODULES[f"ultrasound_deidentification.{module}"].read_text(encoding="utf-8")), set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                defined.add(node.name)
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                defined |= {target.id for target in targets if isinstance(target, ast.Name)}
            elif isinstance(node, ast.ImportFrom):
                defined |= {alias.asname or alias.name for alias in node.names}
        missing += [f"{module}.{name}" for name in names if name not in defined]
    assert not missing
