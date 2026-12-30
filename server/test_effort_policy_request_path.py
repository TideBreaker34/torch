"""Test the effort-policy REQUEST PATH wiring in http.py (TARGET 3). CPU-only, no server, no model, no GPU.

This exercises the actual `_apply_effort_policy` function that http.py's _prepare calls, plus the static EFFORT
mapping that turns a resolved request effort into the template-effort candidates. The real template resolution
(chat.effort against the model's chat template) needs the model and is validated in the operator's GPU window.

Run with the server venv (needs jinja2/tokenizers/markupsafe, which chat.py imports):
  <venv>/bin/python test_effort_policy_request_path.py -v
"""
import sys
import unittest
from pathlib import Path

# The candidate server package lives one level up from this file's directory.
SERVER = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVER))

from torch_server import effort_policy  # noqa: E402
from torch_server.effort_policy import EffortPolicyConfig  # noqa: E402
from torch_server.http import EFFORT, RequestError, _apply_effort_policy  # noqa: E402


def template_candidates(resolved_effort):
    """The template-effort candidates the server would try for a resolved request effort (http.py line ~505).

    Mirrors `s.chat.effort(EFFORT[effort]) if thinking and effort else None`, minus the template itself:
    EFFORT[resolved] is the closest-first list; None when thinking is off or there is no effort.
    """
    if not resolved_effort or resolved_effort == "none":
        return None
    return EFFORT[resolved_effort]


class TestDefaultNoPolicy(unittest.TestCase):
    """With no policy (the default), the request's effort is used unchanged: today's behaviour exactly."""

    def test_none_policy_passes_through(self):
        for req in ("low", "medium", "high", "xhigh", "none", None):
            self.assertEqual(_apply_effort_policy(req, {}, "primary", None), req)

    def test_default_server_has_no_policy(self):
        # Server.effort_policy defaults to None; a body with no torch field is untouched.
        self.assertEqual(_apply_effort_policy("high", {"messages": []}, "coder", None), "high")


class TestRequestPathMapping(unittest.TestCase):
    """Enabled: the request's torch.reasoning_category + role drive the resolved effort."""

    def setUp(self):
        self.policy = EffortPolicyConfig(enabled=True, floor="low")

    def test_routine_category_resolves_low(self):
        body = {"torch": {"reasoning_category": "routine"}}
        self.assertEqual(_apply_effort_policy(None, body, "primary", self.policy), "low")

    def test_moderate_category_resolves_medium(self):
        body = {"torch": {"reasoning_category": "moderate"}}
        self.assertEqual(_apply_effort_policy(None, body, "primary", self.policy), "medium")

    def test_cad_engineering_category_resolves_high(self):
        body = {"torch": {"reasoning_category": "cad_engineering"}}
        self.assertEqual(_apply_effort_policy(None, body, "primary", self.policy), "high")

    def test_no_category_resolves_to_floor(self):
        # No torch field at all: unclassified -> the floor, never below.
        self.assertEqual(_apply_effort_policy(None, {}, "primary", self.policy), "low")

    def test_role_marker_override_wins(self):
        policy = EffortPolicyConfig(enabled=True, floor="low", overrides={"primary": "xhigh"})
        body = {"torch": {"reasoning_category": "routine"}}  # routine->low, but primary override->xhigh
        self.assertEqual(_apply_effort_policy(None, body, "primary", policy), "xhigh")

    def test_explicit_request_effort_never_reduced(self):
        # A request that asked for xhigh is never reduced, even by a routine category.
        body = {"torch": {"reasoning_category": "routine"}}
        self.assertEqual(_apply_effort_policy("xhigh", body, "primary", self.policy), "xhigh")

    def test_explicit_none_respected(self):
        # The policy never turns thinking off, and respects an explicit "none".
        body = {"torch": {"reasoning_category": "cad_engineering"}}
        self.assertEqual(_apply_effort_policy("none", body, "primary", self.policy), "none")

    def test_bad_category_type_rejected(self):
        body = {"torch": {"reasoning_category": 42}}
        with self.assertRaises(RequestError):
            _apply_effort_policy(None, body, "primary", self.policy)

    def test_torch_not_a_dict_is_ignored(self):
        # A malformed torch field (not a dict) is treated as no category, not a crash.
        self.assertEqual(_apply_effort_policy(None, {"torch": "oops"}, "primary", self.policy), "low")


class TestTemplateMappingIntegration(unittest.TestCase):
    """The resolved effort maps to the right template-effort candidates (Qwen4: low/high/xhigh; medium->high)."""

    def setUp(self):
        self.policy = EffortPolicyConfig(enabled=True, floor="low")

    def test_routine_maps_to_low_template(self):
        body = {"torch": {"reasoning_category": "routine"}}
        resolved = _apply_effort_policy(None, body, "primary", self.policy)
        self.assertEqual(template_candidates(resolved), ("low",))

    def test_moderate_maps_to_high_on_qwen4(self):
        # medium resolves to medium at the request level; EFFORT[medium] tries medium, high, xhigh in order.
        # Qwen4's template has no medium, so chat.effort picks high. The candidate list is what the server sends.
        body = {"torch": {"reasoning_category": "moderate"}}
        resolved = _apply_effort_policy(None, body, "primary", self.policy)
        self.assertEqual(resolved, "medium")
        self.assertEqual(template_candidates(resolved), ("medium", "high", "xhigh"))

    def test_cad_engineering_maps_to_high_template(self):
        body = {"torch": {"reasoning_category": "cad_engineering"}}
        resolved = _apply_effort_policy(None, body, "primary", self.policy)
        self.assertEqual(template_candidates(resolved), ("high", "xhigh"))

    def test_none_maps_to_no_template_effort(self):
        self.assertIsNone(template_candidates("none"))
        self.assertIsNone(template_candidates(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
