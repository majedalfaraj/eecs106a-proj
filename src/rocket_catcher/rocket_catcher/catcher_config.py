"""Defaults for main.py's command-line options from config/catcher.yaml (pure Python, no ROS).

The yaml maps option names (as on the command line, without the dashes) to values. main.py loads it
before parsing, so the yaml replaces the defaults written in make_parser() and anything typed on the
command line still wins. Unknown names and wrong types are refused with the list of valid names, so a
typo in the file fails loudly instead of being ignored.
"""
import os

import yaml

DEFAULT_FILE = 'catcher.yaml'


def option_actions(parser):
    """{dest: argparse action} for every option of the parser except --help."""
    return {a.dest: a for a in parser._actions if a.dest not in ('help', 'config')}


def _convert(name, action, value, path):
    if value is None:
        return None
    if action.nargs is not None and isinstance(action.nargs, int):
        if not isinstance(value, (list, tuple)) or len(value) != action.nargs:
            raise ValueError(f'{path}: {name} needs a list of {action.nargs} values, got {value!r}')
        conv = action.type or (lambda x: x)
        return [conv(v) for v in value]
    if action.type is None and action.const is not None and isinstance(action.const, bool):   # store_true
        if not isinstance(value, bool):
            raise ValueError(f'{path}: {name} must be true or false, got {value!r}')
        return value
    conv = action.type or str
    try:
        value = conv(value)
    except (TypeError, ValueError):
        raise ValueError(f'{path}: {name} = {value!r} is not a valid {conv.__name__}') from None
    if action.choices is not None and value not in action.choices:
        raise ValueError(f'{path}: {name} = {value!r} must be one of {list(action.choices)}')
    return value


def load_defaults(path, parser):
    """Read the yaml at path and return {dest: value} for parser.set_defaults."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected "name: value" lines, got {type(data).__name__}')
    actions = option_actions(parser)
    unknown = sorted(set(data) - set(actions))
    if unknown:
        raise ValueError(f'{path}: unknown option(s) {unknown}. Valid names: {sorted(actions)}')
    return {k: _convert(k, actions[k], v, path) for k, v in data.items()}


def default_path(name=DEFAULT_FILE):
    """<package share>/config/<name> (catcher.yaml for main, catcher_v4.yaml for main_v4), or None when the
    package index is unavailable."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('rocket_catcher'), 'config', name)
    except Exception:
        return None


def apply_config(parser, argv, default_file=DEFAULT_FILE):
    """Load --config (or the default file) into the parser's defaults. Returns the path used, or None.
    --config none skips the file."""
    pre, _ = parser.parse_known_args(argv)
    path = pre.config if pre.config else default_path(default_file)
    if path is None or path == 'none':
        return None
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        if pre.config:
            raise FileNotFoundError(f'--config {path}: no such file')
        return None
    parser.set_defaults(**load_defaults(path, parser))
    return path
