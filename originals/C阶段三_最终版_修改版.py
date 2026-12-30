#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Modified phase-3 C report entry point; regenerates data and final report."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / '阶段三' / 'B' / '阶段三回测主流程_修改版.py'


def main():
    spec = importlib.util.spec_from_file_location('modified_pipeline', CORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == '__main__':
    main()
