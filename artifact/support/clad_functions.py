import ast
import math
from pathlib import Path
from beartype import beartype
import torch
from neuralsat.settings import DEFAULTS


def load_functions(path: Path, names: tuple[str, ...]) -> dict:
    # Load selected unchanged CLAD functions for comparison outside production code.
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError('The reference function inventory changed.')
    namespace = {'torch': torch, 'math': math, 'beartype': beartype,
                 'PAIR_BUDGET': DEFAULTS.layernorm_pair_budget, 'PAIR_ENABLED': True,
                 'TIE_BAND': DEFAULTS.layernorm_tie_band}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace
