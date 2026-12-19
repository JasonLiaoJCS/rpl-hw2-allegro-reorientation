"""Validate custom teacher layouts without editing the course CLI or UniLab."""
import sys


def normalize_options(args):
    if not args:
        return args
    options, positional = [], []
    i=1
    while i < len(args):
        arg=args[i]
        if arg == '--config':
            if i+1 == len(args):
                raise SystemExit('--config needs a YAML path')
            options.extend((arg,args[i+1])); i+=2; continue
        if arg in ('--cfg','--help','-h') or arg.startswith('--config='):
            options.append(arg)
        else:
            positional.append(arg)
        i+=1
    return [args[0],*options,*positional]


def checked_main(argv):
    from hw2_dexhand import cli
    from hw2_dexhand.student.layout import validate_teacher_layout

    argv = normalize_options(argv)
    args = cli._build_parser().parse_args(argv)
    if args.command == 'train':
        cfg = cli._compose_target(args.task, args.config, args.overrides)
        validate_teacher_layout(cfg)
    return cli.main(argv)


if __name__ == '__main__':
    raise SystemExit(checked_main(sys.argv[1:]))
