"""python -m polyzero.blender <program.yaml> <out.glb|out.blend> [more outputs]"""
import argparse
import sys

from ..ir import IRError
from .run import BlenderError, compile_program


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m polyzero.blender")
    parser.add_argument("program")
    parser.add_argument("outputs", nargs="+", help=".glb, .blend or .png files")
    args = parser.parse_args()
    bad = [o for o in args.outputs if not o.lower().endswith((".glb", ".blend", ".png"))]
    if bad:
        parser.error(f"outputs must end in .glb, .blend or .png: {', '.join(bad)}")
    try:
        compile_program(args.program, args.outputs)
    except (IRError, BlenderError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
