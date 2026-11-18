import runpy
from pathlib import Path
import sys
import torch


def main():
    # Run unchanged NeuralSAT with CUDA and standard leaf solving but without early MIP presolving.
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; CPU fallback prohibited.')
    source = Path.cwd()
    sys.path.insert(0, str(source))
    from setting import Settings
    Settings.use_mip_verify = False
    runpy.run_path(str(source/'main.py'), run_name='__main__')


if __name__ == '__main__':
    main()
