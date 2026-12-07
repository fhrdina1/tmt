"""
Easily try tests and experiment with guests
"""

import functools
import os
import re
import shlex
import textwrap
from collections.abc import Iterator
from itertools import groupby
from typing import Any, Callable, ClassVar, Optional, Union, cast

import fmf
import fmf.context
import fmf.utils

import tmt
import tmt.base.core
import tmt.base.run
import tmt.config
import tmt.container
import tmt.log
import tmt.steps
import tmt.steps.execute
import tmt.steps.prepare.feature
import tmt.templates
import tmt.utils
from tmt import Plan
from tmt.container import container, simple_field
from tmt.steps.prepare import PreparePlugin
from tmt.utils import Command, GeneralError, Path
from tmt.utils.themes import style

USER_PLAN_NAME = "/user/plan"


ActionHandler = Callable[['Try', Plan], None]
PromptHandler = Callable[['Try'], None]


class ActionMeta(type):
    """Helper meta class to allow enum-like indexing"""

    def __new__(
        cls, name: str, supers: tuple[type, ...], attrdict: dict[str, Any]
    ) -> 'ActionMeta':
        cls._registry: dict[str, Action] = {}
        return super().__new__(cls, name, supers, attrdict)

    def __getattr__(cls, key: str) -> 'Action':
        if key in cls._registry:
            return cls._registry[key]
        raise AttributeError(key)


class Action(metaclass=ActionMeta):
    """Represents an registered action"""

    _registry: ClassVar[dict[str, 'Action']]

    command: str
    help_text: str
    func: ActionHandler
    order: int
    group: int
    exit_loop: bool
    hidden: bool
    prompt_function: Optional[PromptHandler]

    def __init__(
        self,
        command: str,
        shortcut: Optional[str] = None,
        order: int = 0,
        group: int = 0,
        exit_loop: bool = False,
        hidden: bool = False,
        prompt_function: Optional[PromptHandler] = None,
    ) -> None:
        self.command = command.lower()
        self.shortcut = shortcut.lower() if shortcut else None
        self.order = order
        self.group = group
        self.exit_loop = exit_loop
        self.hidden = hidden
        self.prompt_function = prompt_function

        def _add_action(action: str) -> None:
            if action in Action._registry:
                existing_action = Action._registry[action]
                raise ValueError(
                    f"The '{action}' is already registered for action "
                    f"'{existing_action.command}' (function: {existing_action.func.__name__})"
                )
            Action._registry[action] = self

        # Add action for the command
        _add_action(command)

        # Add action for the shortcut if present
        if shortcut:
            _add_action(shortcut)

    def __call__(self, func: ActionHandler) -> ActionHandler:
        self.func = func
        self.help_text = (
            textwrap.dedent(func.__doc__).strip().splitlines()[0] if func.__doc__ else ""
        ).lower()
        return func

    @classmethod
    def find(cls, command: str) -> 'Action':
        action = cls._registry[command]

        # Do not expose hidden actions
        if action.hidden:
            raise KeyError("Hidden action")

        return action

    @classmethod
    def get_sorted_actions(cls) -> list['Action']:
        """Get unique actions sorted by group and order"""
        seen_functions: set[ActionHandler] = set()
        actions: list[Action] = []
        for action in sorted(
            cls._registry.values(), key=lambda x: (x.group, x.order, x.func.__name__)
        ):
            if action.func not in seen_functions:
                actions.append(action)
                seen_functions.add(action.func)
        return actions

    @functools.cached_property
    def command_length(self) -> int:
        """
        Calculate the command length in the menu including possible separate shortcut,
        e.g. 'command [shortcut]' in case the shortcut not matched in the command
        """
        # Count the length of the displayed action command
        # plus the possible shortcut, e.g. 'command [shortcut]'
        if self.shortcut is None or self.command.find(self.shortcut) != -1:
            return len(self.command)

        # Calculate the padding according to menu item being 'command [shortcut]'
        return len(self.command) + len(self.shortcut) + 3

    @functools.cached_property
    def longest_command_length(self) -> int:
        """
        Calculate longest command in the menu including possible
        separate shortcut. Do not count the actions hidden in the menu.
        """
        return max(
            action.command_length for action in Action._registry.values() if not action.hidden
        )

    @functools.cached_property
    def menu_item(self) -> str:
        """
        Show menu with the keyboard shortcut highlighted if present.
        If the shortcut does not match string in the command,
        display it next to the command in square brackets.
        """
        padding = " " * (self.longest_command_length + 3 - self.command_length)

        # No shortcut
        if self.shortcut is None:
            return style(self.command, fg="bright_blue") + padding + self.help_text

        # Find the key in the command and highlight it
        shortcut_index: int = self.command.find(self.shortcut) if self.shortcut else -1

        # If shortcut cannot be found in the command, add it next to the command in brackets
        if shortcut_index == -1:
            return (
                style(self.command + f' [{self.shortcut}]', fg="bright_blue")
                + padding
                + self.help_text
            )

        before = style(self.command[:shortcut_index], fg="bright_blue")
        highlighted_key = style(
            self.command[shortcut_index : shortcut_index + (len(self.shortcut))],
            fg="blue",
            bold=True,
            underline=True,
        )
        after = style(self.command[shortcut_index + len(self.shortcut) :], fg="bright_blue")

        return before + highlighted_key + after + padding + self.help_text


def select_try_plans(
    tree: tmt.Tree,
    run: 'tmt.base.run.Run',
    plan_names: Optional[tuple[str, ...]],
    logger: tmt.log.Logger,
) -> list[Plan]:
    """
    Select plans for the ``tmt try`` command

    Use the plans provided on the command line, or the default plans
    from the user config, or the default plan template.
    """

    # Search for matching plans if plan names provided
    if plan_names:
        logger.debug("Plan names filter", fmf.utils.listed(plan_names, quote="'"))
        plans = tree.plans(names=list(plan_names), run=run)
        if not plans:
            raise GeneralError(f"No plan matching '{fmf.utils.listed(plan_names)}' found.")
        logger.debug("Matching plans found", tmt.utils.format_value(plans))
        return plans

    # Check user config for custom default plans. Search for all plans
    # starting with the default user plan name (there might be more
    # than just one).
    config_tree = tmt.config.Config(logger).fmf_tree
    if config_tree is not None:
        plan_name = re.escape(USER_PLAN_NAME)
        # cast: once fmf is properly annotated, cast() would not be needed.
        # pyright isn't able to infer the type.
        user_plans = list(cast(Iterator[fmf.Tree], config_tree.prune(names=[f"^{plan_name}"])))
        if user_plans:
            # Since the tree without user plans was already adjusted, we need to adjust
            # each user plan in separation and merge them to the main tree.
            for user_plan in user_plans:
                user_plan.adjust(
                    fmf.context.Context(**tree.fmf_context),
                    case_sensitive=False,
                    decision_callback=tmt.base.core.create_adjust_callback(logger),
                    additional_rules=tree._additional_rules,
                )
                plan_dict: dict[str, Any] = {user_plan.name: user_plan.data}
                tree.tree.update(plan_dict)
            logger.debug("Use the default user plan config.")
            plans = tree.plans(names=[f"^{plan_name}"], run=run)
            logger.debug("Matching plans found", tmt.utils.format_value(plans))
            return plans

    # Use the default plan template otherwise
    plan_name = re.escape(tmt.templates.DEFAULT_PLAN_NAME)
    plan_dict = tmt.utils.yaml_to_dict(tmt.templates.MANAGER.render_default_plan())
    tree.tree.update(plan_dict)
    logger.debug("Use the default plan template.")
    plans = tree.plans(names=[f"^{plan_name}"], run=run)
    logger.debug("Matching plans found", tmt.utils.format_value(plans))
    return plans


def select_tests(
    tree: tmt.Tree,
    *,
    names: Optional[list[str]] = None,
    directory: Optional[Path] = None,
    logger: tmt.log.Logger,
) -> list[tmt.Test]:
    """
    Select tests for the ``tmt try`` command

    Use the provided names, or the tests under the given directory,
    which is the current working directory by default.
    """

    tmt.Test.cli_invocation = None  # Reset possible previous filtering

    directory = directory or Path.cwd()

    if names:
        tests = tree.tests(names=names)
        if not tests:
            raise GeneralError(f"No test matching '{fmf.utils.listed(names)}' found.")
        test_names = names

    # Default to tests under the current working directory
    else:
        if not tree.root:
            logger.debug("No fmf tree root, no tests.")
            return []

        try:
            relative_path = directory.relative_to(tree.root)

        except ValueError:
            logger.debug(
                f"Directory '{directory}' is outside the fmf root '{tree.root}', no tests."
            )
            return []

        # Escape the path so that directory names containing regular
        # expression metacharacters select the right tests. The root
        # of the tree needs a special case, an escaped dot would match
        # nothing.
        if relative_path == Path('.'):
            test_names = ['^/']
        else:
            test_names = [f"^/{re.escape(str(relative_path))}"]

        tests = tree.tests(names=test_names)
        if not tests:
            logger.warning(f"No tests found under the '{relative_path}' directory.")

    # Short debug info about what was found
    logger.debug("Test name filter", fmf.utils.listed(test_names, quote="'"))
    logger.debug("Matching tests found", tmt.utils.format_value(tests))

    # Inject the test filtering options into the Test class
    tmt.Test.store_cli_invocation(
        context=None,
        options={"names": [f"^{re.escape(test.name)}$" for test in tests]},
    )

    return tests


def _tests_selected_on_cli() -> bool:
    """
    Check whether tests were already selected on the command line
    """

    return any(
        tmt.Test._opt(option)
        for option in ('names', 'filters', 'conditions', 'links', 'failed_only')
    )


def _attach_login(plans: list[Plan]) -> None:
    """
    Attach a login instance to each plan
    """

    for plan in plans:
        plan.login = tmt.steps.Login(
            logger=plan.provision._logger.descend(),
            step=plan.provision,
            order=tmt.steps.PHASE_END,
        )


@container
class TrySession:
    """
    State needed by the interactive menu on top of ``tmt run``

    Carries all the ``tmt try`` specifics which cannot be expressed
    as regular ``tmt run`` options, and which are shared by both
    ``tmt try`` and ``tmt run --try``.
    """

    #: Use the default plans from the user config or the template.
    select_default_plans: bool = False
    #: Plan names given on the ``tmt try`` command line.
    plan_names: Optional[tuple[str, ...]] = None
    #: Test names given on the ``tmt try`` command line.
    test_names: Optional[tuple[str, ...]] = None
    #: The first action to run, resolved automatically if not set.
    initial_action: Optional['Action'] = None
    #: Use test results to compute the exit code.
    exit_code: bool = True
    #: Force this verbosity level on the menu steps.
    default_verbosity: Optional[tmt.log.VerbosityLevel] = None
    #: Enable all steps regardless of the step selection.
    enable_all_steps: bool = False
    #: Try-specific prepare shortcuts.
    epel: bool = False
    fips: bool = False
    install: tuple[str, ...] = ()
    #: Images and provision methods given on the command line.
    image_and_how: tuple[str, ...] = ()
    #: Show the welcome message with the summary.
    show_welcome: bool = False
    #: Tests selected for the session, filled by :py:meth:`prepare_run`.
    tests: list[tmt.Test] = simple_field(default_factory=list[tmt.Test])

    @classmethod
    def for_run(cls) -> 'TrySession':
        """
        Prepare the session for ``tmt run --try``

        Unlike ``tmt try``, do not execute anything before the user
        asks for it.
        """

        return cls(initial_action=Action.start_ask)

    def prepare_run(self, run: 'tmt.base.run.Run') -> None:
        """
        Select plans and tests for the run
        """

        assert run.tree is not None  # narrow type

        if self.select_default_plans:
            run.select_plans(select_try_plans(run.tree, run, self.plan_names, run._logger))

        if self.test_names is not None:
            self.tests = select_tests(run.tree, names=list(self.test_names), logger=run._logger)

        elif run.data is None and not _tests_selected_on_cli():
            self.tests = select_tests(run.tree, logger=run._logger)

    def resolve_initial_action(self) -> 'Action':
        """
        Choose the first action of the menu
        """

        if self.initial_action is not None:
            return self.initial_action

        return Action.start_test if self.tests else Action.start_ask


class Try(tmt.utils.Common):
    def __init__(
        self,
        *,
        tree: tmt.Tree,
        logger: tmt.log.Logger,
        default_verbosity: Optional[tmt.log.VerbosityLevel] = 3,
        cleanup_on_quit: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Just store the tree
        """

        super().__init__(logger=logger, **kwargs)

        self.tree = tree
        self.tests: list[tmt.Test] = []
        self.plans: list[Plan] = []
        self._previous_test_dir: Optional[Path] = None
        self.image_and_how = self.opt("image_and_how")
        self.cli_options = ["epel", "fips", "install"]

        # When the menu runs as part of the run pipeline, cleaning up
        # here would break the steps which are yet to be executed
        self.cleanup_on_quit = cleanup_on_quit

        # Use the default verbosity level unless user explicitly
        # requested a different level on the command line
        if default_verbosity is not None and self.verbosity_level == 0:
            self.verbosity_level = default_verbosity

        # Use the interactive mode during test execution
        execute_invocation = tmt.steps.execute.Execute.cli_invocation
        if execute_invocation is None:
            tmt.steps.execute.Execute.store_cli_invocation(
                context=None,
                options={"interactive": True},
            )
        else:
            execute_invocation.options["interactive"] = True

    def _show_exception(self, exc: Exception) -> None:
        """
        A little helper for consistent exception reporting.
        """

        tmt.utils.show_exception(
            exc,
            traceback_verbosity=tmt.utils.TracebackVerbosity.DEFAULT,
            include_logfiles=True,
        )

    def check_tests(self, directory: Optional[Path] = None) -> None:
        """
        Check for available tests
        """

        self.tests = select_tests(
            self.tree,
            names=list(self.opt("test")) or None,
            directory=directory,
            logger=self._logger,
        )

    def welcome(self) -> None:
        """
        Welcome message with summary of what we're going to try
        """

        parts = ["Let's try"]

        # Test names, login, or something
        test_names = [style(test.name, fg="red") for test in self.tests]
        if self.opt("login"):
            parts += [style("login", fg="red")]
        elif test_names and not self.opt("ask"):
            parts += [fmf.utils.listed(test_names, 'test', max=3)]
        else:
            parts += ["something"]
        parts += ["with"]

        # Plan names
        plan_names = [style(plan.name, fg="magenta") for plan in self.plans]
        parts += [fmf.utils.listed(plan_names, 'plan', max=3)]

        # Image names
        if self.image_and_how:
            parts += ["on"]
            image_names = [style(image, fg="blue") for image in self.image_and_how]
            parts += [fmf.utils.listed(image_names)]

        self.print(" ".join(parts) + ".")

    def choose_action(self) -> 'Action':
        """
        Print menu, get next action
        """

        while True:
            # Get unique actions for menu display, sorted by group and order
            displayed_actions = Action.get_sorted_actions()

            menu_lines = ["", "What do we do next?"]

            # Group actions dynamically by their group attribute
            for _, group_actions in groupby(displayed_actions, key=lambda x: x.group):
                group_list = list(group_actions)
                menu_lines.extend(
                    f"    {action.menu_item}" for action in group_list if not action.hidden
                )
                menu_lines.append("")

            self.print("\n".join(menu_lines))

            try:
                answer = input("> ")
            except EOFError:
                return Action.quit

            try:
                self.print("")
                return Action.find(answer)
            except KeyError:
                self.print(style(f"Invalid action '{answer}'.", fg="red"))

    def action_start(self, plan: Plan) -> None:
        """
        Common start actions
        """

        plan.wake()

    @Action("start_test", hidden=True)
    def action_start_test(self, plan: Plan) -> None:
        """
        Start with testing
        """

        self.action_start(plan)

        plan.discover.go()
        plan.provision.go()
        try:
            plan.prepare.go()
        except GeneralError as error:
            self._show_exception(error)
            return
        plan.execute.go()

    @Action("start_login", hidden=True)
    def action_start_login(self, plan: Plan) -> None:
        """
        Start with login
        """

        self.action_start(plan)

        plan.provision.go()
        try:
            plan.prepare.go()
        except GeneralError as error:
            self._show_exception(error)
            return
        assert plan.login is not None  # Narrow type
        plan.login.go(force=True)

    @Action("start_ask", hidden=True)
    def action_start_ask(self, plan: Plan) -> None:
        """
        Ask what to do
        """

        self.action_start(plan)

        plan.provision.go()

    @Action("test", shortcut="t", order=1, group=1)
    def action_test(self, plan: Plan) -> None:
        """
        Rediscover tests and execute them again
        """

        plan.discover.go(force=True)
        plan.execute.go(force=True)

    @Action("login", shortcut="l", order=2, group=1)
    def action_login(self, plan: Plan) -> None:
        """
        Log into the guest for experimenting
        """

        assert plan.login is not None  # Narrow type
        plan.login.go(force=True)

    def prompt_verbose(self) -> None:
        """
        Prompt for verbosity level.
        """
        self.print("What verbose level do you need?")
        answer = input(f"Choose 0-3, hit Enter to keep {self.verbosity_level}> ")

        if answer == "":
            self.print(f"Keeping verbose level {self.verbosity_level}.")
            return

        try:
            verbosity_level = tmt.log.normalize_verbosity_level(answer)

            if verbosity_level is None:
                self.print(f"Invalid level '{answer}'.")

            else:
                self.verbosity_level = verbosity_level
                self.print(f"Switched to verbose level {self.verbosity_level}.")

        except GeneralError:
            self.print(f"Invalid level '{answer}'.")

    @Action("verbose", shortcut="v", order=4, group=1, prompt_function=prompt_verbose)
    def action_verbose(self, plan: Plan) -> None:
        """
        Set the desired level of verbosity.
        """
        for step in plan.steps(enabled_only=False):
            step.verbosity_level = self.verbosity_level
            for phase in step.phases():
                phase.verbosity_level = self.verbosity_level

    def prompt_debug(self) -> None:
        """
        Prompt for debug level.
        """
        self.print("Which debug level would you like?")
        answer = input(f"Choose 0-3, hit Enter to keep {self.debug_level}> ")

        if answer == "":
            self.print(f"Keeping debug level {self.debug_level}.")
            return

        try:
            debug_level = tmt.log.normalize_debug_level(answer)

            if debug_level is None:
                self.print(f"Invalid level '{answer}'.")

            else:
                self.debug_level = debug_level
                self.print(f"Switched to debug level {self.debug_level}.")

        except GeneralError:
            self.print(f"Invalid level '{answer}'.")

    @Action("debug", shortcut="b", order=5, group=1, prompt_function=prompt_debug)
    def action_debug(self, plan: Plan) -> None:
        """
        Choose a different debugging level
        """

        for step in plan.steps(enabled_only=False):
            step.debug_level = self.debug_level
            for phase in step.phases():
                phase.debug_level = self.debug_level

    @Action("discover", shortcut="d", order=6, group=2)
    def action_discover(self, plan: Plan) -> None:
        """
        Gather information about tests to be executed
        """

        plan.discover.go(force=True)

    @Action("prepare", shortcut="p", order=7, group=2)
    def action_prepare(self, plan: Plan) -> None:
        """
        Prepare the environment for testing
        """

        try:
            plan.prepare.go(force=True)
        except GeneralError as error:
            self._show_exception(error)

    @Action("execute", shortcut="e", order=8, group=2)
    def action_execute(self, plan: Plan) -> None:
        """
        Run tests using the specified executor
        """

        plan.execute.go(force=True)

    @Action("report", shortcut="r", order=9, group=2)
    def action_report(self, plan: Plan) -> None:
        """
        Provide test results overview and send reports
        """

        plan.report.go(force=True)

    @Action("finish", shortcut="f", order=10, group=2)
    def action_finish(self, plan: Plan) -> None:
        """
        Perform the user defined finishing tasks
        """

        plan.finish.go()

    @Action("cleanup", shortcut="c", order=11, group=2)
    def action_cleanup(self, plan: Plan) -> None:
        """
        Clean up guests and prune the workdir
        """

        plan.cleanup.go()

    @Action("keep", shortcut="k", order=12, group=3, exit_loop=True)
    def action_keep(self, plan: Plan) -> None:
        """
        Exit the session but keep the run for later use
        """

        run_id = style(str(plan.run_workdir), fg="magenta")
        self.print(f"Run {run_id} kept unfinished. See you soon!")

    @Action("quit", shortcut="q", order=13, group=3, exit_loop=True)
    def action_quit(self, plan: Plan) -> None:
        """
        Clean up the run and quit the session
        """

        # Clean up the run unless already done. When the menu is part
        # of the run pipeline, the cleanup is left to the pipeline.
        if self.cleanup_on_quit and plan.cleanup.status() != "done":
            plan.cleanup.go()

        # Mention the run id and say good bye
        run_id = style(str(plan.run_workdir), fg="magenta")
        self.print(f"Run {run_id} successfully finished. Bye for now!")

    def _handle_interactive_prompt(
        self,
        prompt: str,
        context: str,
        handler: Callable[[str], None],
        error_message: Optional[str] = None,
    ) -> None:
        quit_message = f"Exiting {context} mode."
        quit_action = Action.quit
        while True:
            self.print(
                style(f"Enter {prompt} (or '\\{quit_action.shortcut}' to quit): ", fg="green")
            )
            try:
                user_input = input("> ")
            except (KeyboardInterrupt, EOFError):
                self.print(quit_message)
                break

            if not user_input or user_input == f'\\{quit_action.shortcut}':
                self.print(quit_message)
                break

            try:
                handler(user_input)
            except Exception as error:
                tmt.utils.show_exception_as_warning(
                    exception=error,
                    message=error_message.format(user_input) if error_message else str(error),
                    include_logfiles=True,
                    logger=self._logger,
                )

    @Action("lcd", order=3, group=1)
    def action_local_change_directory(self, plan: Plan) -> None:
        """
        Change directory on the local host, discover tests there
        Use case(s):
        1. Run the test you're currently in

        :raises tmt.utils.DiscoverError: If no metadata is found in the current directory
        :raises tmt.utils.GeneralError: If the directory is outside the fmf root or
            if the directory does not exist
        """

        def handler(dir_path: Union[str, Path]) -> None:
            if not plan.fmf_root:
                raise tmt.utils.DiscoverError("No metadata found in the current directory.")

            fmf_root = plan.fmf_root.resolve()
            dir_path = Path(dir_path).resolve()

            if not dir_path.exists():
                raise tmt.utils.GeneralError(f"No such file or directory: '{dir_path}'")

            if not dir_path.is_relative_to(fmf_root):
                raise tmt.utils.GeneralError(
                    f"Directory '{dir_path}' is outside the fmf root: {fmf_root}"
                )

            os.chdir(dir_path)
            current_test_dir = Path.cwd()

            # Rediscover tests ONLY if directory changed
            if (
                self._previous_test_dir is None
                or self._previous_test_dir.resolve() != current_test_dir.resolve()
            ):
                self.print(f"Changed directory to: {current_test_dir}")
                self.check_tests(current_test_dir)
                self.print("Matching tests found\n" + tmt.utils.format_value(self.tests))
                self._previous_test_dir = current_test_dir

        self._handle_interactive_prompt(
            prompt="directory path",
            context="local change directory",
            handler=handler,
        )

    @Action("host", shortcut="h", order=3, group=1)
    def action_host(self, plan: Plan) -> None:
        """
        Run command on the host
        """

        def handler(command: str) -> None:
            Command(*shlex.split(command)).run(
                cwd=plan.workdir, logger=self._logger, interactive=True
            )

        self._handle_interactive_prompt(
            prompt="command",
            context="host command",
            handler=handler,
            error_message="'{0}' command failed to run",
        )

    def handle_options(self, plan: Plan) -> None:
        """
        Choose requested cli option
        """

        for option in self.cli_options:
            if self.opt(option):
                getattr(self, f"handle_{option}")(plan)

    def handle_epel(self, plan: Plan) -> None:
        """
        Enable EPEL repository
        """

        # tmt run prepare --how feature --epel enabled
        # cast: linters do not detect the class `get_class_data()`
        # returns, it's reported as `type[Unknown]`. mypy does not care,
        # pyright does.
        prepare_data_class = cast(  # type: ignore[redundant-cast]
            type[tmt.steps.prepare.feature.PrepareFeatureData],
            tmt.steps.prepare.feature.PrepareFeature.get_data_class(),
        )

        if not tmt.container.container_has_field(prepare_data_class, 'epel'):
            raise GeneralError("Feature 'epel' is not available.")

        # ignore[reportCallIssue,call-arg,unused-ignore]: thanks to
        # dynamic nature of the data class, the field is indeed unknown
        # to type checkers.
        data = prepare_data_class(
            name="tmt-try-epel",
            how='feature',
            epel="enabled",  # type: ignore[reportCallIssue,call-arg,unused-ignore]
        )

        phase: PreparePlugin[Any] = cast(
            PreparePlugin[Any],
            PreparePlugin.delegate(plan.prepare, data=data),
        )

        plan.prepare._phases.append(phase)

    def handle_fips(self, plan: Plan) -> None:
        """
        Enable FIPS mode
        """

        # tmt run prepare --how feature --fips enabled
        # cast: linters do not detect the class `get_class_data()`
        # returns, it's reported as `type[Unknown]`. mypy does not care,
        # pyright does.
        prepare_data_class = cast(  # type: ignore[redundant-cast]
            type[tmt.steps.prepare.feature.PrepareFeatureData],
            tmt.steps.prepare.feature.PrepareFeature.get_data_class(),
        )

        if not tmt.container.container_has_field(prepare_data_class, 'fips'):
            raise GeneralError("Feature 'fips' is not available.")

        # ignore[reportCallIssue,call-arg,unused-ignore]: thanks to
        # dynamic nature of the data class, the field is indeed unknown
        # to type checkers.
        data = prepare_data_class(
            name="tmt-try-fips",
            how='feature',
            order=tmt.steps.TRY_PHASE_ORDER_PREPARE_FEATURE_FIPS,
            fips="enabled",  # type: ignore[reportCallIssue,call-arg,unused-ignore]
        )

        phase: PreparePlugin[Any] = cast(
            PreparePlugin[Any],
            PreparePlugin.delegate(plan.prepare, data=data),
        )

        plan.prepare._phases.append(phase)

    def handle_install(self, plan: Plan) -> None:
        """
        Install local rpm package on the guest.
        """

        # tmt run prepare --how install --package PACKAGE
        from tmt.steps.prepare.install import PrepareInstallData

        data = PrepareInstallData(
            name="tmt-try-install",
            how='install',
            package=list(self.opt("install")),
        )

        phase: PreparePlugin[Any] = cast(
            PreparePlugin[Any],
            PreparePlugin.delegate(plan.prepare, data=data),
        )

        plan.prepare._phases.append(phase)

    def go(self) -> None:
        """
        Run the interactive session
        """

        session = TrySession(
            select_default_plans=True,
            plan_names=tuple(self.opt("plan") or ()) or None,
            test_names=tuple(self.opt("test") or ()) or None,
            initial_action=(
                Action.start_login
                if self.opt("login")
                else Action.start_ask
                if self.opt("ask")
                else None
            ),
            exit_code=False,
            default_verbosity=self.verbosity_level,
            enable_all_steps=True,
            epel=bool(self.opt("epel")),
            fips=bool(self.opt("fips")),
            install=tuple(self.opt("install") or ()),
            image_and_how=tuple(self.image_and_how or ()),
            show_welcome=True,
        )

        # Let the run prepare the workdir, plans and steps, and open
        # the interactive menu instead of executing the plans
        run = tmt.base.run.Run(
            tree=self.tree,
            logger=self._logger,
            parent=self,
            cli_invocation=self._inherited_cli_invocation,
        )
        run.try_session = session
        run.go()

    def menu(self, action: Optional['Action'] = None) -> None:
        """
        Run the interactive menu, start with the given action
        """

        # Set the default verbosity level, handle options
        for plan in self.plans:
            self.handle_options(plan)
            self.action_verbose(plan)

        action = action or Action.start_ask

        # Loop over the actions
        try:
            while True:
                # Handle separate prompting for certain actions
                if action.prompt_function:
                    action.prompt_function(self)

                # Handle the individual actions
                for plan in self.plans:
                    plan.header()
                    action.func(self, plan)

                # Finish if action requests loop exit
                if action.exit_loop:
                    break

                action = self.choose_action()

        # Make sure we clean up when interrupted
        except KeyboardInterrupt:
            for plan in self.plans:
                self.action_quit(plan)

    @classmethod
    def run_menu(
        cls,
        *,
        run: 'tmt.base.run.Run',
        logger: tmt.log.Logger,
        session: Optional[TrySession] = None,
        cleanup_on_quit: bool = True,
    ) -> None:
        """
        Open the interactive menu for an already prepared run

        Used by ``tmt run --try`` and ``tmt try``: plans, workdir and
        step options have been already prepared by the run, only the
        menu is started.

        :param cleanup_on_quit: when set, the guests are cleaned up
            when the menu is left. When the menu runs as part of the
            run pipeline, the cleanup is left to the pipeline.
        """

        if session is None:
            session = TrySession.for_run()

        import tmt.cli

        attempt = cls(
            tree=cast(tmt.Tree, run.tree),
            logger=logger,
            parent=run,
            default_verbosity=(
                session.default_verbosity
                if session.default_verbosity is not None
                else run.verbosity_level
            ),
            cleanup_on_quit=cleanup_on_quit,
            cli_invocation=tmt.cli.CliInvocation.from_options(
                {
                    'test': list(session.test_names or []),
                    'plan': [],
                    'login': session.initial_action is Action.start_login,
                    'ask': session.initial_action is Action.start_ask,
                    'epel': session.epel,
                    'fips': session.fips,
                    'install': list(session.install),
                    'image_and_how': session.image_and_how,
                }
            ),
        )

        attempt._workdir = run.run_workdir
        attempt.plans = list(run.plans)
        attempt.tests = list(session.tests)
        attempt.image_and_how = session.image_and_how

        _attach_login(attempt.plans)

        if session.show_welcome:
            attempt.welcome()

        attempt.menu(session.resolve_initial_action())
