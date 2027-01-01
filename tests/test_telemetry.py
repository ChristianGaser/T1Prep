"""Telemetry has one opt-out for every entry point and sends no personal data.

Up to 0.8.0 ``segment.py`` called ``sentry_sdk.init`` unconditionally:
``--no-track`` only silenced the bash summary event, the Python entry points
had no opt-out at all, and with the ``sentry_sdk`` defaults a crash uploaded
the input path (in the exception message and in every frame's local
variables), ``sys.argv`` and the host name.  Neuroimaging paths carry
subject identifiers.  These tests pin what replaced it (``_telemetry``).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import _telemetry  # noqa: E402

try:
    import sentry_sdk
except ImportError:  # pragma: no cover - sentry-sdk is a dependency
    sentry_sdk = None

# A subject identifier as it shows up in real input paths
SUBJECT = "Mueller_Hans_1957-03-12"
SUBJECT_PATH = f"/data/clinic/{SUBJECT}/anat/sub-{SUBJECT}_T1w.nii.gz"


def _without_opt_out():
    """os.environ without T1PREP_NO_TRACK and DO_NOT_TRACK."""
    return {
        k: v for k, v in os.environ.items()
        if k not in (_telemetry.NO_TRACK_ENV, "DO_NOT_TRACK")
    }


class TestTheOptOut(unittest.TestCase):
    def test_telemetry_is_on_unless_a_variable_says_otherwise(self):
        self.assertTrue(_telemetry.telemetry_enabled({}))

    def test_either_variable_switches_it_off(self):
        for name in (_telemetry.NO_TRACK_ENV, "DO_NOT_TRACK"):
            for value in ("1", "true", "YES", "on"):
                with self.subTest(name=name, value=value):
                    self.assertFalse(_telemetry.telemetry_enabled({name: value}))

    def test_zero_false_no_off_or_empty_leave_it_on(self):
        for value in ("", "0", "false", "No", "off", " 0 "):
            with self.subTest(value=value):
                self.assertTrue(
                    _telemetry.telemetry_enabled({"DO_NOT_TRACK": value})
                )

    def test_switched_off_sentry_is_not_even_initialised(self):
        fake = types.ModuleType("sentry_sdk")
        fake.init = mock.Mock()
        with mock.patch.dict(sys.modules, {"sentry_sdk": fake}), \
                mock.patch.dict(os.environ, {_telemetry.NO_TRACK_ENV: "1"}):
            self.assertFalse(_telemetry.init_crash_reporting())
        fake.init.assert_not_called()


class TestThePrivacyOptions(unittest.TestCase):
    """sentry-sdk 3 renamed them; both generations must switch collection off."""

    def test_data_collection_where_sentry_knows_it(self):
        known = {"dsn", "data_collection", "send_default_pii"}
        self.assertEqual(_telemetry._privacy_options(known), {
            "data_collection": {"user_info": False,
                                "stack_frame_variables": False,
                                "frame_context_lines": 0},
        })

    def test_the_old_names_otherwise(self):
        known = {"dsn", "send_default_pii", "include_local_variables",
                 "include_source_context"}
        self.assertEqual(_telemetry._privacy_options(known), {
            "send_default_pii": False, "include_local_variables": False,
            "include_source_context": False,
        })

    @unittest.skipIf(sentry_sdk is None, "sentry-sdk not installed")
    def test_the_installed_sentry_knows_every_option_passed(self):
        from sentry_sdk.consts import DEFAULT_OPTIONS

        options = _telemetry._privacy_options(DEFAULT_OPTIONS)
        self.assertTrue(options)
        self.assertLessEqual(set(options), set(DEFAULT_OPTIONS))


class TestTheScrubber(unittest.TestCase):
    """``_scrub_event`` keeps an allow-list; everything else is dropped."""

    EVENT = {
        "event_id": "0123456789abcdef0123456789abcdef",
        "timestamp": "2026-10-25T12:00:00Z",
        "level": "error",
        "platform": "python",
        "release": "0.8.0",
        "server_name": "lab-workstation-7",
        "extra": {"sys.argv": ["segment.py", "--input", SUBJECT_PATH]},
        "breadcrumbs": {"values": [{"message": f"loading {SUBJECT_PATH}"}]},
        "user": {"username": "gaser"},
        "contexts": {
            "runtime": {"name": "CPython", "version": "3.12.4",
                        "build": "3.12.4 (main) [Clang]"},
            "os": {"name": "Darwin", "kernel_version": "lab-workstation-7"},
        },
        "exception": {"values": [{
            "type": "FileNotFoundError",
            "value": f"[Errno 2] No such file or directory: '{SUBJECT_PATH}'",
            "module": None,
            "mechanism": {"type": "excepthook", "handled": False,
                          "meta": {"errno": {"number": 2}}},
            "stacktrace": {"frames": [{
                "filename": "nibabel/loadsave.py",
                "abs_path": "/Users/gaser/venv/nibabel/loadsave.py",
                "module": "nibabel.loadsave",
                "function": "load",
                "lineno": 101,
                "in_app": False,
                "pre_context": ["try:"],
                "context_line": "stat_result = os.stat(filename)",
                "post_context": ["except OSError:"],
                "vars": {"filename": SUBJECT_PATH},
            }]},
        }]},
    }

    def test_only_exception_types_and_their_locations_survive(self):
        scrubbed = _telemetry._scrub_event(json.loads(json.dumps(self.EVENT)))
        text = json.dumps(scrubbed)
        for secret in (SUBJECT, "lab-workstation-7", "gaser", "sys.argv",
                       "loadsave.py", "os.stat", "Clang"):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, text)

        exc = scrubbed["exception"]["values"][0]
        self.assertEqual(exc["type"], "FileNotFoundError")
        self.assertNotIn("value", exc)
        self.assertEqual(exc["mechanism"], {"type": "excepthook", "handled": False})
        self.assertEqual(exc["stacktrace"]["frames"], [{
            "module": "nibabel.loadsave", "function": "load",
            "lineno": 101, "in_app": False,
        }])
        self.assertEqual(scrubbed["release"], "0.8.0")
        self.assertEqual(scrubbed["contexts"],
                         {"runtime": {"name": "CPython", "version": "3.12.4"}})

    def test_an_event_without_an_exception_is_not_sent(self):
        self.assertIsNone(_telemetry._scrub_event(
            {"level": "error", "message": f"cannot read {SUBJECT_PATH}"}
        ))


# Runs in a subprocess: sentry_sdk installs process-wide hooks, and the
# unhandled exception goes through the real sys.excepthook as in segment.py.
# The network is blocked and the transport only records what would be sent.
_CRASH = textwrap.dedent("""
    import atexit, json, os, socket, sys

    def _blocked(*args, **kwargs):
        raise OSError("network blocked by the test")

    socket.socket.connect = _blocked
    socket.create_connection = _blocked

    import sentry_sdk
    from sentry_sdk.transport import Transport

    sent = []

    class Record(Transport):
        def capture_envelope(self, envelope):
            sent.append({
                "text": envelope.serialize().decode("utf-8", "replace"),
                "events": [item.payload.json for item in envelope.items
                           if item.type == "event"],
            })

        def flush(self, *args, **kwargs):
            pass

        def kill(self):
            pass

    real_init = sentry_sdk.init

    def init(*args, **kwargs):
        kwargs.update(dsn="https://public@127.0.0.1:9/1", transport=Record)
        return real_init(*args, **kwargs)

    sentry_sdk.init = init

    # What sentry_sdk collected before the scrubber, to check the init options
    raw = []

    @atexit.register
    def dump():
        with open(sys.argv[1], "w") as f:
            json.dump({"sent": sent, "raw": raw}, f)

    from t1prep import _telemetry

    scrub = _telemetry._scrub_event

    def record_and_scrub(event, hint=None):
        raw.append(json.loads(json.dumps(event, default=repr)))
        return scrub(event, hint)

    _telemetry._scrub_event = record_and_scrub

    print("active" if _telemetry.init_crash_reporting() else "inactive",
          flush=True)

    def load(filename):
        raise FileNotFoundError(2, "No such file or directory", filename)

    load(os.environ["SUBJECT_PATH"])
""")


@unittest.skipIf(sentry_sdk is None, "sentry-sdk not installed")
class TestACrashReport(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # A stand-in package: only _telemetry is needed, not torch & co.
        package = self.tmp / "pkg" / "t1prep"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text('__version__ = "9.9.9"\n')
        shutil.copy(_SRC / "t1prep" / "_telemetry.py", package)
        (self.tmp / "run").mkdir()
        self.script = self.tmp / "run" / "crash.py"
        self.script.write_text(_CRASH)

    def crash(self, **env):
        out = self.tmp / "sent.json"
        run_env = _without_opt_out()
        run_env.update(PYTHONPATH=str(self.tmp / "pkg"),
                       SUBJECT_PATH=SUBJECT_PATH, **env)
        done = subprocess.run(
            [sys.executable, str(self.script), str(out)],
            capture_output=True, text=True, timeout=120, env=run_env,
            cwd=self.tmp,
        )
        self.assertEqual(done.returncode, 1, done.stderr)
        dumped = json.loads(out.read_text())
        return done, dumped["sent"], dumped["raw"]

    def test_it_names_the_exception_and_where_but_not_the_subject(self):
        done, sent, _ = self.crash()
        # "inactive" here means sentry_sdk.init raised: sentry-sdk 3 rejects
        # the 2.x privacy options, and reporting was silently off
        self.assertEqual(done.stdout.strip(), "active", done.stderr)
        self.assertEqual(len(sent), 1)
        text = sent[0]["text"]
        self.assertNotIn(SUBJECT, text)
        self.assertNotIn(str(self.tmp), text)

        (event,) = sent[0]["events"]
        for key in ("server_name", "extra", "breadcrumbs", "user", "modules"):
            self.assertNotIn(key, event)
        self.assertEqual(event["release"], "9.9.9")
        exc = event["exception"]["values"][-1]
        self.assertEqual(exc["type"], "FileNotFoundError")
        self.assertNotIn("value", exc)
        frames = exc["stacktrace"]["frames"]
        self.assertEqual(frames[-1]["function"], "load")
        for frame in frames:
            self.assertLessEqual(
                set(frame), {"module", "function", "lineno", "in_app"}
            )

    def test_sentry_collects_no_variables_source_or_user(self):
        # The scrubber drops them anyway; this holds the init options to the
        # installed sentry_sdk, whose option names changed in 3.0
        done, _, raw = self.crash()
        self.assertEqual(done.stdout.strip(), "active", done.stderr)
        (event,) = raw
        self.assertNotIn("user", event)
        frames = [frame for exc in event["exception"]["values"]
                  for frame in exc["stacktrace"]["frames"]]
        self.assertTrue(frames)
        for frame in frames:
            for key in ("vars", "context_line", "pre_context", "post_context"):
                self.assertNotIn(key, frame)

    def test_the_opt_out_sends_nothing(self):
        done, sent, raw = self.crash(DO_NOT_TRACK="1")
        self.assertEqual(done.stdout.strip(), "inactive")
        self.assertEqual(sent, [])
        self.assertEqual(raw, [])


class TestTheEntryPointsPassTheChoiceOn(unittest.TestCase):
    def test_t1prep_run_has_no_track(self):
        from t1prep.t1prep import _build_parser

        parser = _build_parser()
        self.assertTrue(parser.parse_args(["x.nii"]).track)
        self.assertFalse(parser.parse_args(["x.nii", "--no-track"]).track)

    def test_the_segmentation_subprocess_gets_the_choice(self):
        from t1prep.t1prep import Options, _environment

        with mock.patch.dict(os.environ, _without_opt_out(), clear=True):
            self.assertEqual(_environment(Options(track=False))[_telemetry.NO_TRACK_ENV], "1")
            self.assertNotIn(_telemetry.NO_TRACK_ENV, _environment(Options()))

    def test_the_launcher_forwards_the_switch(self):
        from t1prep.launch.options import build_arguments

        self.assertNotIn("--no-track", build_arguments({}, {"track": "1"}))
        self.assertIn("--no-track", build_arguments({"track": False}, {"track": "1"}))
        # Switched off in the defaults file: nothing left for the form to say
        self.assertNotIn("--no-track", build_arguments({"track": False}, {"track": "0"}))

    def test_the_orchestrator_exports_the_choice(self):
        # The Python processes only see what T1Prep exports
        text = (_ROOT / "scripts" / "T1Prep").read_text()
        self.assertIn("then export T1PREP_NO_TRACK=1; fi", text)


class TestTheCounts(unittest.TestCase):
    """``scripts/T1Prep`` reports how many images it processed, and no more."""

    def sent(self, *counts, **env):
        environment = {**_without_opt_out(), **env}
        with mock.patch.dict(os.environ, environment, clear=True), \
                mock.patch("requests.post") as post:
            _telemetry.report_counts(*counts)
        return [[json.loads(part) for part in call.kwargs["data"].split("\n")]
                for call in post.call_args_list]

    def test_one_event_and_one_more_for_failures(self):
        (head, kind, event), = self.sent(3, 0)
        self.assertEqual((kind["type"], event["level"]), ("event", "info"))
        self.assertEqual(event["extra"], {"n_success": 3, "n_errors": 0})
        self.assertEqual(head["event_id"], event["event_id"])
        self.assertEqual({key for key, _ in event["tags"]}, {"version", "system"})
        self.assertEqual([event["level"] for _, _, event in self.sent(1, 2)], ["info", "error"])

    def test_nothing_after_an_opt_out(self):
        self.assertEqual(self.sent(3, 1, T1PREP_NO_TRACK="1"), [])

    def test_no_connection_is_no_failure(self):
        with mock.patch.dict(os.environ, _without_opt_out(), clear=True), \
                mock.patch("requests.post", side_effect=OSError):
            _telemetry.report_counts(1, 0)


if __name__ == "__main__":
    unittest.main()
