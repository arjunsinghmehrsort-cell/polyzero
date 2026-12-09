"""python -m polyzero.ir validate|canon|convert <in> [out]"""
import argparse
import json
import sys
from pathlib import Path

from . import IRError, canonical, load, save, validate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m polyzero.ir")
    parser.add_argument("command", choices=["validate", "canon", "convert"])
    parser.add_argument("input")
    parser.add_argument("output", nargs="?")
    args = parser.parse_args(argv)
    if args.command == "convert" and not args.output:
        parser.error("convert needs an output file")

    try:
        program = load(args.input)
        if args.command == "validate":
            errors = validate(program)
            if errors:
                print("\n".join(errors), file=sys.stderr)
                return 1
            print("ok")
        elif args.command == "canon":
            text = json.dumps(canonical(program), indent=2)
            if args.output:
                Path(args.output).write_text(text + "\n", encoding="utf-8")
            else:
                print(text)
        else:
            save(program, args.output)
    except (IRError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
