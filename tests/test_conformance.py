"""Conformance tests for built-in adapters. Mirrors what third-party adapters
must include in their own test suite."""

from __future__ import annotations

from roboeval.policies.random_policy import RandomPolicy
from roboeval.suites.dummy import DummySuite
from roboeval.testing import assert_policy_conforms, assert_suite_conforms


def test_random_policy_conforms() -> None:
    assert_policy_conforms(RandomPolicy, action_dim=7)


def test_dummy_suite_conforms() -> None:
    assert_suite_conforms(DummySuite)
