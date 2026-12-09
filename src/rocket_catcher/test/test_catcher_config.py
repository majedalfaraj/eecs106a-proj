"""config/catcher_v4.yaml -> main_v4.py and config/catcher.yaml -> main.py (v5) option defaults
(no ROS: make_parser is lifted out of the main files with ast)."""
import argparse
import ast
import os

import pytest

from rocket_catcher.catcher_config import apply_config, load_defaults

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(PKG, 'config', 'catcher_v4.yaml')
CONFIG_V5 = os.path.join(PKG, 'config', 'catcher.yaml')


def make_parser(name='main_v4.py'):
    src = open(os.path.join(PKG, 'rocket_catcher', name)).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'make_parser')
    ns = {'argparse': argparse}
    exec(ast.get_source_segment(src, fn), ns)
    return ns['make_parser']()


def test_shipped_config_loads_and_has_the_measured_values():
    parser = make_parser()
    path = apply_config(parser, ['--config', CONFIG])
    assert path == CONFIG
    a = parser.parse_args([])
    assert a.closing_axis == '-x' and a.close_time == 0.5 and a.open_time == 0.5
    assert a.rocket_length == pytest.approx(0.165)
    assert a.workspace_min == [-0.60, 0.15, 0.00] and a.Kd == 0.0 and a.color is None


def test_command_line_overrides_the_file():
    parser = make_parser()
    argv = ['--config', CONFIG, '--Kp', '3', '--rocket_length', '0.2']
    apply_config(parser, argv)
    a = parser.parse_args(argv)
    assert a.Kp == 3.0 and a.rocket_length == 0.2 and a.close_time == 0.5


def test_config_none_keeps_code_defaults():
    parser = make_parser()
    assert apply_config(parser, ['--config', 'none']) is None
    assert parser.parse_args([]).rocket_length == 0.15


def test_bad_files_are_refused(tmp_path):
    parser = make_parser()
    cases = {'typo.yaml': 'rocket_lenght: 0.2\n', 'type.yaml': 'Kp: fast\n',
             'choice.yaml': 'stamp: maybe\n', 'list.yaml': 'workspace_min: [0, 1]\n'}
    for name, text in cases.items():
        p = tmp_path / name
        p.write_text(text)
        with pytest.raises(ValueError):
            load_defaults(str(p), parser)
    with pytest.raises(FileNotFoundError):
        apply_config(make_parser(), ['--config', str(tmp_path / 'missing.yaml')])


def test_every_main_option_is_in_the_shipped_file():
    """So the file stays the one place to look (run-time-only flags excepted)."""
    parser = make_parser()
    run_only = {'dry_run', 'print_velocities', 'config'}
    names = {a.dest for a in parser._actions if a.dest != 'help'} - run_only
    assert names <= set(load_defaults(CONFIG, parser)), names - set(load_defaults(CONFIG, parser))


def test_v5_config_loads_and_covers_every_option():
    parser = make_parser('main.py')
    assert apply_config(parser, ['--config', CONFIG_V5]) == CONFIG_V5
    a = parser.parse_args([])
    assert a.grasp_percentile == 25.0 and a.closing_axis == '-x' and a.rocket_length == pytest.approx(0.165)
    assert a.Kp == pytest.approx(3.3) and a.Ki == 0.0 and a.tripod_mode == 'steer'
    run_only = {'dry_run', 'print_velocities', 'config'}
    names = {x.dest for x in parser._actions if x.dest != 'help'} - run_only
    assert names <= set(load_defaults(CONFIG_V5, parser)), names - set(load_defaults(CONFIG_V5, parser))
