from types import SimpleNamespace
from typing import Any, cast

import click
import pytest

import tmt
import tmt.base.run
import tmt.cli.trying
import tmt.log
import tmt.steps.cleanup
import tmt.steps.discover
import tmt.steps.execute
import tmt.steps.finish
import tmt.steps.prepare
import tmt.steps.provision
import tmt.steps.report
import tmt.trying
import tmt.utils
from tmt.utils import Path


@pytest.mark.parametrize(
    ('params', 'expected'),
    [
        (
            {'image_and_how': ('fedora@virtual',), 'arch': None, 'flavor': None},
            {'image': 'fedora', 'how': 'virtual'},
        ),
        (
            {'image_and_how': ('fedora@virtual',), 'arch': 'aarch64', 'flavor': None},
            {'image': 'fedora', 'how': 'virtual', 'arch': 'aarch64'},
        ),
        (
            {'image_and_how': ('@local',), 'arch': None, 'flavor': None},
            {'how': 'local'},
        ),
        (
            {'image_and_how': (), 'arch': 'aarch64', 'flavor': None},
            {'arch': 'aarch64'},
        ),
        (
            {'image_and_how': ('fedora@minute',), 'arch': None, 'flavor': 'u1.large'},
            {'image': 'fedora', 'how': 'minute', 'flavor': 'u1.large'},
        ),
        (
            {'image_and_how': ('fedora@minute',), 'arch': 'aarch64', 'flavor': 'u1.small'},
            {'image': 'fedora', 'how': 'minute', 'arch': 'aarch64', 'flavor': 'u1.small'},
        ),
        (
            {'image_and_how': ('fedora@virtual',), 'arch': None, 'flavor': 'u1.large'},
            {'image': 'fedora', 'how': 'virtual', 'flavor': 'u1.large'},
        ),
        (
            {'image_and_how': (), 'arch': None, 'flavor': 'u1.nano'},
            {'flavor': 'u1.nano'},
        ),
    ],
)
def test_options_arch_and_flavor(params: dict[str, Any], expected: dict[str, Any]):
    assert tmt.cli.trying._construct_trying_provision_options(params) == expected


@pytest.mark.parametrize(
    ('args', 'expected'),
    [
        # No step options
        (['fedora@minute'], (['fedora@minute'], None)),
        (['fedora@local'], (['fedora@local'], None)),
        ([], ([], None)),
        # Step options are split on the first step name
        (
            ['fedora@minute', 'provision', '--flavor', 'u1.large'],
            (['fedora@minute'], ['provision', '--flavor', 'u1.large']),
        ),
        (
            ['fedora@local', 'prepare', '--insert', '--how', 'install', '--package', 'tree'],
            (['fedora@local'], ['prepare', '--insert', '--how', 'install', '--package', 'tree']),
        ),
        # The first step wins
        (
            ['fedora@local', 'prepare', '--insert', 'provision', '--how', 'container'],
            (['fedora@local'], ['prepare', '--insert', 'provision', '--how', 'container']),
        ),
        # A step name consumed as an option value must not trigger the split
        (
            ['-t', 'provision', 'fedora@local'],
            (['-t', 'provision', 'fedora@local'], None),
        ),
        (
            ['--test', 'prepare', 'fedora@local'],
            (['--test', 'prepare', 'fedora@local'], None),
        ),
        # The `--option=value` syntax does not consume the next argument
        (['--test=provision', 'fedora@local'], (['--test=provision', 'fedora@local'], None)),
        # Try options given after the image are kept
        (
            ['fedora@local', '-p', '/plans/basic', 'prepare', '--how', 'shell'],
            (['fedora@local', '-p', '/plans/basic'], ['prepare', '--how', 'shell']),
        ),
        # A step name after the `--` separator is a positional argument
        (['--', 'provision'], (['--', 'provision'], None)),
        # Abbreviated step names are resolved to the full name
        (
            ['fedora@minute', 'prov', '--flavor', 'u1.large'],
            (['fedora@minute'], ['provision', '--flavor', 'u1.large']),
        ),
        (
            ['fedora@local', 'prep', '--how', 'shell'],
            (['fedora@local'], ['prepare', '--how', 'shell']),
        ),
        # Ambiguous abbreviations are not treated as step names
        (['fedora@local', 'p', 'x'], (['fedora@local', 'p', 'x'], None)),
    ],
)
def test_split_step_arguments(args: list[str], expected: tuple[list[str], Any]):
    assert tmt.cli.trying.split_step_arguments(args, tmt.cli.trying.try_command) == expected


def make_try_context(image_and_how: tuple[str, ...]) -> click.Context:
    """
    Prepare a click context resembling the one of `tmt try`
    """

    context = click.Context(tmt.cli.trying.try_command, info_name='try')
    context.params = {'image_and_how': image_and_how}
    context.obj = SimpleNamespace(steps=set(), run=None)

    return context


@pytest.fixture(name='reset_cli_invocations')
def fixture_reset_cli_invocations() -> Any:
    """
    Reset the class-level CLI invocation storage before and after a test
    """

    klass_list: list[Any] = [
        tmt.Test,
        tmt.Plan,
        tmt.base.run.Run,
        tmt.steps.discover.Discover,
        tmt.steps.provision.Provision,
        tmt.steps.prepare.Prepare,
        tmt.steps.execute.Execute,
        tmt.steps.report.Report,
        tmt.steps.finish.Finish,
        tmt.steps.cleanup.Cleanup,
    ]

    def _reset() -> None:
        for klass in klass_list:
            klass.cli_invocation = None

            # Step classes may have stored multiple invocations
            if hasattr(klass, 'cli_invocations'):
                klass.cli_invocations = []

    _reset()

    yield

    _reset()


@pytest.mark.usefixtures('reset_cli_invocations')
@pytest.mark.parametrize(
    ('image_and_how', 'step_arguments', 'expected'),
    [
        # The `--how` option is injected from the `image@method` syntax
        (
            ('fedora@container',),
            ['provision', '--image', 'quay.io/fedora/rawhide'],
            {'how': 'container', 'image': 'quay.io/fedora/rawhide'},
        ),
        # An explicit `--how` option is respected and not duplicated
        (
            ('fedora@container',),
            ['provision', '--how', 'container', '--image', 'quay.io/fedora/rawhide'],
            {'how': 'container', 'image': 'quay.io/fedora/rawhide'},
        ),
        # Options of other steps are applied as well
        (
            ('fedora@local',),
            ['prepare', '--insert', '--how', 'shell', '--script', 'true'],
            {'how': 'shell'},
        ),
    ],
)
def test_apply_step_arguments(
    image_and_how: tuple[str, ...], step_arguments: list[str], expected: dict[str, Any]
) -> None:
    tmt.cli.trying.stash_step_arguments(step_arguments)
    tmt.cli.trying._apply_step_arguments(make_try_context(image_and_how))

    invocations = [
        tmt.steps.provision.Provision.cli_invocation,
        tmt.steps.prepare.Prepare.cli_invocation,
    ]
    invocation = next(invocation for invocation in invocations if invocation is not None)

    for key, value in expected.items():
        assert invocation.options[key] == value
        assert invocation.option_sources[key] == click.core.ParameterSource.COMMANDLINE


@pytest.mark.usefixtures('reset_cli_invocations')
def test_apply_step_arguments_unsupported_method() -> None:
    tmt.cli.trying.stash_step_arguments(['provision', '--how', 'bogus'])

    with pytest.raises(tmt.utils.GeneralError, match='unsupported method'):
        tmt.cli.trying._apply_step_arguments(make_try_context(('fedora@container',)))


@pytest.mark.usefixtures('reset_cli_invocations')
def test_apply_step_arguments_invalid_subcommand() -> None:
    tmt.cli.trying.stash_step_arguments(['prepare', 'bogus-argument'])

    with pytest.raises(tmt.utils.GeneralError, match='Invalid subcommand'):
        tmt.cli.trying._apply_step_arguments(make_try_context(('fedora@container',)))


@pytest.mark.usefixtures('reset_cli_invocations')
def test_apply_step_arguments_unknown_option() -> None:
    tmt.cli.trying.stash_step_arguments(['provision', '--bogus'])

    with pytest.raises(click.UsageError, match=r'[Nn]o such option'):
        tmt.cli.trying._apply_step_arguments(make_try_context(('fedora@container',)))


#: Test data used by the CLI mapping tests
TRY_DATA_PATH = Path(__file__).parent.parent / 'try' / 'basic' / 'data'
TRY_CONFIG_PATH = Path(__file__).parent.parent / 'try' / 'basic' / 'config'


def make_tree(root: Path, logger: tmt.log.Logger) -> tmt.Tree:
    """
    Create a simple metadata tree with a couple of tests
    """

    (root / '.fmf').mkdir(parents=True)
    (root / '.fmf' / 'version').write_text('1\n')

    for name in ('one', 'two', 'sub/three'):
        directory = root / 'tests' / name
        directory.mkdir(parents=True)
        (directory / 'main.fmf').write_text('test: /bin/true\n')

    return tmt.Tree(logger=logger, path=root)


@pytest.mark.usefixtures('reset_cli_invocations')
def test_select_tests_from_directory(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, root_logger: tmt.log.Logger
) -> None:
    root = Path(str(tmp_path))
    tree = make_tree(root, root_logger)

    monkeypatch.chdir(root / 'tests' / 'sub')

    tests = tmt.trying.select_tests(tree, logger=root_logger)

    assert [test.name for test in tests] == ['/tests/sub/three']

    invocation = tmt.Test.cli_invocation
    assert invocation is not None
    assert invocation.options['names'] == [r'^/tests/sub/three$']


@pytest.mark.usefixtures('reset_cli_invocations')
def test_select_tests_from_tree_root(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, root_logger: tmt.log.Logger
) -> None:
    root = Path(str(tmp_path))
    tree = make_tree(root, root_logger)

    monkeypatch.chdir(root)

    tests = tmt.trying.select_tests(tree, logger=root_logger)

    assert {test.name for test in tests} == {'/tests/one', '/tests/sub/three', '/tests/two'}


@pytest.mark.usefixtures('reset_cli_invocations')
def test_select_tests_explicit_names(tmp_path: Any, root_logger: tmt.log.Logger) -> None:
    tree = make_tree(Path(str(tmp_path)), root_logger)

    tests = tmt.trying.select_tests(tree, names=['^/tests/one$'], logger=root_logger)

    assert [test.name for test in tests] == ['/tests/one']


@pytest.mark.usefixtures('reset_cli_invocations')
def test_select_tests_outside_tree(tmp_path: Any, root_logger: tmt.log.Logger) -> None:
    root = Path(str(tmp_path)) / 'tree'
    tree = make_tree(root, root_logger)

    outside = Path(str(tmp_path)) / 'outside'
    outside.mkdir()

    assert tmt.trying.select_tests(tree, directory=outside, logger=root_logger) == []


@pytest.mark.usefixtures('reset_cli_invocations')
def test_select_tests_no_tests(tmp_path: Any, root_logger: tmt.log.Logger) -> None:
    root = Path(str(tmp_path))
    tree = make_tree(root, root_logger)

    directory = root / 'empty'
    directory.mkdir()

    assert tmt.trying.select_tests(tree, directory=directory, logger=root_logger) == []

    invocation = tmt.Test.cli_invocation
    assert invocation is not None
    assert invocation.options['names'] == []


@pytest.mark.parametrize(
    ('initial_action', 'tests', 'expected'),
    [
        (tmt.trying.Action.start_login, [], tmt.trying.Action.start_login),
        (tmt.trying.Action.start_ask, [], tmt.trying.Action.start_ask),
        (None, [], tmt.trying.Action.start_ask),
        (None, [object()], tmt.trying.Action.start_test),
    ],
)
def test_resolve_initial_action(
    initial_action: Any, tests: list[Any], expected: tmt.trying.Action
) -> None:
    session = tmt.trying.TrySession(initial_action=initial_action)
    session.tests = cast(Any, tests)

    assert session.resolve_initial_action() is expected


def test_try_maps_options_into_session(
    run_tmt: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions: list[Any] = []

    monkeypatch.setattr(
        tmt.trying.Try,
        'run_menu',
        lambda *, run, logger, session=None: sessions.append(session),
    )
    monkeypatch.setattr(tmt.base.run.Run, 'finish', lambda self, **kwargs: None)

    result = run_tmt(
        '--root',
        str(TRY_DATA_PATH),
        'try',
        '-l',
        '-p',
        '/plans/basic',
        env={'TMT_WORKDIR_ROOT': str(tmp_path)},
    )

    assert result.exit_code == 0
    assert len(sessions) == 1

    session = sessions[0]
    assert session.initial_action is tmt.trying.Action.start_login
    assert session.exit_code is False
    assert session.default_verbosity == 3
    assert session.plan_names == ('/plans/basic',)


def test_run_try_creates_session(
    run_tmt: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions: list[Any] = []

    monkeypatch.setattr(
        tmt.trying.Try,
        'run_menu',
        lambda *, run, logger, session=None: sessions.append(session),
    )
    monkeypatch.setattr(tmt.base.run.Run, 'finish', lambda self, **kwargs: None)

    result = run_tmt(
        '--root',
        str(TRY_DATA_PATH),
        'run',
        '--try',
        'plans',
        '-n',
        '/plans/basic',
        env={'TMT_WORKDIR_ROOT': str(tmp_path)},
    )

    assert result.exit_code == 0
    assert len(sessions) == 1

    session = sessions[0]
    assert session.exit_code is True
    assert session.select_default_plans is False
    assert session.initial_action is tmt.trying.Action.start_ask
    assert session.tests == []


def test_try_uses_user_plans(run_tmt: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    plans: list[str] = []

    def fake_run_menu(*, run: Any, logger: Any, session: Any = None) -> None:
        plans.extend(plan.name for plan in run.plans)

    monkeypatch.setattr(tmt.trying.Try, 'run_menu', fake_run_menu)
    monkeypatch.setattr(tmt.base.run.Run, 'finish', lambda self, **kwargs: None)

    result = run_tmt(
        '--root',
        str(TRY_DATA_PATH),
        'try',
        '-a',
        env={
            'TMT_CONFIG_DIR': str(TRY_CONFIG_PATH),
            'TMT_WORKDIR_ROOT': str(tmp_path),
        },
    )

    assert result.exit_code == 0
    assert plans == ['/user/plan']
