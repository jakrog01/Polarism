"""Observable errors respect visitor dependency severity."""

from unittest.mock import Mock

import pytest

from polarism.results.result_node import ResultNode
from polarism.results.results_manager import ResultsManager
from polarism.results.visitors.result_visitor import ResultVisitor


class Visitor(ResultVisitor):
    def __init__(self, names: set[str], fatal: bool) -> None:
        self.names = names
        self.fatal_on_error = fatal
        self.abort = Mock()
        self.calls = 0

    def needs(self, nodes: list[ResultNode]) -> set[str]:
        return self.names

    def visit_all(self, nodes: list[ResultNode], **context) -> None:
        self.calls += 1


def failing_node() -> ResultNode:
    def fail(**context):
        raise RuntimeError("observable failed")

    return ResultNode("broken", fail, lambda value: value, None, None, None,
                      True, True, None, False)


def test_optional_only_observable_failure_disables_visitor() -> None:
    manager = ResultsManager()
    manager.nodes = [failing_node()]
    optional = Visitor({"broken"}, fatal=False)
    unaffected = Visitor(set(), fatal=True)
    manager.add_visitor(optional)
    manager.add_visitor(unaffected)

    with pytest.warns(UserWarning, match="optional visitor.*disabling"):
        manager.step(0.0)
    manager.step(1.0)

    assert optional.calls == 0
    optional.abort.assert_called_once()
    assert unaffected.calls == 2


def test_required_observable_dependency_remains_fatal() -> None:
    manager = ResultsManager()
    manager.nodes = [failing_node()]
    manager.add_visitor(Visitor({"broken"}, fatal=False))
    manager.add_visitor(Visitor({"broken"}, fatal=True))

    with pytest.raises(RuntimeError, match="observable failed"):
        manager.step(0.0)
