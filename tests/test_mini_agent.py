import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mini_agent


class TestMiniAgentCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_mini_agent_")
        self.workspace = Path(self._tmp.name)
        self.toolkit = mini_agent.WorkspaceToolkit(
            workspace_root=self.workspace,
            auto_approve=True,
            with_web=False,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_workspace_sandbox_blocks_escapes(self) -> None:
        with self.assertRaises(ValueError):
            mini_agent._resolve_in_workspace(self.workspace, "../escape.txt")
        with self.assertRaises(ValueError):
            mini_agent._resolve_in_workspace(self.workspace, r"C:\Windows\win.ini")
        inside = mini_agent._resolve_in_workspace(self.workspace, "sub/ok.txt")
        self.assertTrue(inside.is_relative_to(self.workspace.resolve()))

    def test_read_file_line_ranges_and_dir_rejection(self) -> None:
        sub = self.workspace / "subdir"
        sub.mkdir()
        dir_res = self.toolkit.read_file("subdir")
        self.assertIn("directory", dir_res.lower())

        sample = self.workspace / "sample.txt"
        sample.write_text("\n".join(f"line-{i}" for i in range(1, 21)), encoding="utf-8", newline="\n")
        res = self.toolkit.read_file("sample.txt", start_line=5, end_line=8)
        self.assertIn("5: line-5", res)
        self.assertIn("8: line-8", res)
        self.assertNotIn("4: line-4", res)
        self.assertNotIn("9: line-9", res)
        self.assertIn("of 20 total lines", res)

    def test_edit_file_exact_missing_ambiguous_and_empty(self) -> None:
        target = self.workspace / "code.py"
        target.write_text("alpha = 1\nbeta = 2\nalpha = 1\n", encoding="utf-8", newline="\n")

        empty_res = self.toolkit.edit_file("code.py", "", "x")
        self.assertIn("empty", empty_res.lower())

        missing_res = self.toolkit.edit_file("code.py", "gamma = 3", "gamma = 4")
        self.assertIn("not found", missing_res.lower())

        ambiguous_res = self.toolkit.edit_file("code.py", "alpha = 1", "alpha = 9")
        self.assertIn("ambiguous", ambiguous_res.lower())
        self.assertIn("2", ambiguous_res)

        ok_res = self.toolkit.edit_file("code.py", "beta = 2", "beta = 42")
        self.assertIn("successfully", ok_res.lower())
        self.assertIn("beta = 42", target.read_text(encoding="utf-8"))

    def test_grep_search_finds_expected_lines(self) -> None:
        (self.workspace / "a.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8", newline="\n")
        (self.workspace / "b.txt").write_text("nothing here\nworld peace\n", encoding="utf-8", newline="\n")
        res = self.toolkit.grep_search("world")
        self.assertIn("a.py:2:", res)
        self.assertIn("b.txt:2:", res)

    def test_run_command_python_path_and_truncation(self) -> None:
        res = self.toolkit.run_command('python -c "print(\'ok\')"')
        self.assertIn("exit_code: 0", res)
        self.assertIn("ok", res)

        long_res = self.toolkit.run_command('python -c "print(\'A\' * 6000)"')
        self.assertIn("truncated", long_res)
        self.assertLess(len(long_res), 4200)

    def test_prune_old_tool_outputs_preserves_schema_and_recent_four(self) -> None:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "fix bugs"},
        ]
        for idx in range(1, 7):
            call_id = f"call_{idx}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": f"PAYLOAD_{idx}_" + ("X" * 3000),
                }
            )

        orig_count = len(messages)
        pruned = mini_agent.prune_old_tool_outputs(messages, threshold_chars=5000, keep_recent_tool_msgs=4)
        self.assertEqual(pruned, 2)
        self.assertEqual(len(messages), orig_count)

        tool_msgs = [m for m in messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 6)
        self.assertTrue(tool_msgs[0]["content"].startswith("[pruned tool output:"))
        self.assertTrue(tool_msgs[1]["content"].startswith("[pruned tool output:"))
        for kept_idx in range(2, 6):
            self.assertTrue(tool_msgs[kept_idx]["content"].startswith(f"PAYLOAD_{kept_idx + 1}_"))

    def test_consecutive_loop_guard(self) -> None:
        guard = mini_agent.ConsecutiveLoopGuard(warn_at=2, abort_at=4)

        # Alternating [unittest, edit_file, unittest] must NOT trigger duplicate warnings
        c1, w1, a1 = guard.record("run_command", {"command": "python -m unittest"})
        c2, w2, a2 = guard.record("edit_file", {"path": "a.py", "old_text": "1", "new_text": "2"})
        c3, w3, a3 = guard.record("run_command", {"command": "python -m unittest"})
        self.assertEqual((c1, w1, a1), (0, False, False))
        self.assertEqual((c2, w2, a2), (0, False, False))
        self.assertEqual((c3, w3, a3), (0, False, False))
        self.assertEqual(guard.duplicate_tool_calls, 0)
        self.assertEqual(guard.max_consecutive_duplicates, 0)

        # Strictly consecutive identical calls MUST warn at 2 and abort at 4
        _, warn1, abort1 = guard.record("run_command", {"command": "python -m unittest"})
        self.assertEqual((warn1, abort1), (False, False))
        _, warn2, abort2 = guard.record("run_command", {"command": "python -m unittest"})
        self.assertEqual((warn2, abort2), (True, False))
        _, warn3, abort3 = guard.record("run_command", {"command": "python -m unittest"})
        self.assertEqual((warn3, abort3), (True, False))
        _, warn4, abort4 = guard.record("run_command", {"command": "python -m unittest"})
        self.assertEqual((warn4, abort4), (True, True))
        self.assertEqual(guard.max_consecutive_duplicates, 4)


if __name__ == "__main__":
    unittest.main()
