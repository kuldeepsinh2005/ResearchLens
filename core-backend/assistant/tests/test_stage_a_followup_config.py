"""Stage A follow-up tests for backend-qa Gunicorn thread and worker startup validation."""

from __future__ import annotations

import os
import subprocess
import sys

from django.test import SimpleTestCase

from config.env_validation import validate_qa_gunicorn_config


def _base_prod_env(**overrides: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.getcwd(),
        "DJANGO_SETTINGS_MODULE": "config.settings_prod",
        "DJANGO_SECRET_KEY": "stagea-followup-test-secret-key-at-least-50-characters-long",
        "DJANGO_DEBUG": "False",
        "DJANGO_ALLOWED_HOSTS": "localhost,127.0.0.1,backend-web,backend-qa",
        "POSTGRES_DB": "researchlens_test",
        "POSTGRES_USER": "rl_test",
        "POSTGRES_PASSWORD": "test-only-password",
    }
    env.update(overrides)
    return env


def _run_startup_check(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "import config.wsgi"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class StageAGunicornValidationHelperTests(SimpleTestCase):
    def test_defaults_and_valid_custom_values_pass(self):
        self.assertEqual(validate_qa_gunicorn_config({}, max_concurrent=2, max_waiting=2), 6)
        self.assertEqual(
            validate_qa_gunicorn_config({"QA_GUNICORN_THREADS": "8"}, max_concurrent=3, max_waiting=3),
            8,
        )
        self.assertEqual(
            validate_qa_gunicorn_config(
                {"QA_GUNICORN_THREADS": "6", "QA_GUNICORN_WORKERS": "1", "WEB_CONCURRENCY": "1"},
                max_concurrent=2,
                max_waiting=2,
            ),
            6,
        )
        self.assertEqual(
            validate_qa_gunicorn_config(
                {"QA_GUNICORN_THREADS": "6", "GUNICORN_CMD_ARGS": "--workers 1 --timeout 120"},
                max_concurrent=2,
                max_waiting=2,
            ),
            6,
        )

    def test_invalid_relationship_and_overrides_rejected_with_clear_messages(self):
        with self.assertRaises(ValueError) as ctx_conc:
            validate_qa_gunicorn_config({}, max_concurrent=3, max_waiting=2)
        msg_conc = str(ctx_conc.exception)
        self.assertIn("QA_GUNICORN_THREADS=6", msg_conc)
        self.assertIn("QA_MAX_CONCURRENT=3", msg_conc)
        self.assertIn("QA_MAX_WAITING=2", msg_conc)
        self.assertIn("minimum required=7", msg_conc)

        with self.assertRaises(ValueError) as ctx_wait:
            validate_qa_gunicorn_config({}, max_concurrent=2, max_waiting=3)
        self.assertIn("minimum required=7", str(ctx_wait.exception))

        for bad_threads in ("", "   ", "abc", "6.0", "true", "0", "-1", "129"):
            with self.subTest(bad_threads=bad_threads):
                with self.assertRaises(ValueError):
                    validate_qa_gunicorn_config(
                        {"QA_GUNICORN_THREADS": bad_threads},
                        max_concurrent=2,
                        max_waiting=2,
                    )

        for override_env in (
            {"QA_GUNICORN_WORKERS": "2"},
            {"QA_GUNICORN_WORKERS": ""},
            {"QA_GUNICORN_WORKERS": "   "},
            {"WEB_CONCURRENCY": "2"},
            {"WEB_CONCURRENCY": "0"},
            {"GUNICORN_CMD_ARGS": "--workers 2"},
            {"GUNICORN_CMD_ARGS": "--workers=3"},
            {"GUNICORN_CMD_ARGS": "-w 2"},
            {"GUNICORN_CMD_ARGS": "-w2"},
            {"GUNICORN_CMD_ARGS": "--threads 4"},
            {"GUNICORN_CMD_ARGS": "--threads=4", "QA_GUNICORN_THREADS": "6"},
            {"GUNICORN_CMD_ARGS": "'unclosed"},
        ):
            with self.subTest(override_env=override_env):
                with self.assertRaises(ValueError):
                    validate_qa_gunicorn_config(override_env, max_concurrent=2, max_waiting=2)


class StageAStartupValidationPathTests(SimpleTestCase):
    def test_backend_qa_startup_accepts_defaults_and_valid_custom_values(self):
        proc_default = _run_startup_check(_base_prod_env(BACKEND_SERVICE_ROLE="qa"))
        self.assertEqual(proc_default.returncode, 0, msg=proc_default.stderr)

        proc_custom = _run_startup_check(
            _base_prod_env(
                BACKEND_SERVICE_ROLE="qa",
                QA_MAX_CONCURRENT="3",
                QA_MAX_WAITING="3",
                QA_GUNICORN_THREADS="8",
            )
        )
        self.assertEqual(proc_custom.returncode, 0, msg=proc_custom.stderr)

    def test_backend_qa_startup_rejects_increasing_concurrency_or_waiting_without_threads(self):
        proc_conc = _run_startup_check(
            _base_prod_env(BACKEND_SERVICE_ROLE="qa", QA_MAX_CONCURRENT="3", QA_MAX_WAITING="2")
        )
        self.assertNotEqual(proc_conc.returncode, 0)
        self.assertIn("ImproperlyConfigured", proc_conc.stderr)
        self.assertIn("QA_GUNICORN_THREADS=6", proc_conc.stderr)
        self.assertIn("QA_MAX_CONCURRENT=3", proc_conc.stderr)
        self.assertIn("minimum required=7", proc_conc.stderr)

        proc_wait = _run_startup_check(
            _base_prod_env(
                BACKEND_SERVICE_ROLE="qa",
                QA_MAX_CONCURRENT="2",
                QA_MAX_WAITING="3",
                QA_GUNICORN_THREADS="6",
            )
        )
        self.assertNotEqual(proc_wait.returncode, 0)
        self.assertIn("ImproperlyConfigured", proc_wait.stderr)
        self.assertIn("QA_MAX_WAITING=3", proc_wait.stderr)
        self.assertIn("minimum required=7", proc_wait.stderr)

    def test_backend_qa_startup_rejects_invalid_numeric_and_worker_overrides(self):
        for bad_env in (
            {"QA_GUNICORN_THREADS": "   "},
            {"QA_GUNICORN_THREADS": "six"},
            {"QA_MAX_CONCURRENT": "0"},
            {"QA_MAX_WAITING": "-1"},
            {"WEB_CONCURRENCY": "2"},
            {"QA_GUNICORN_WORKERS": "2"},
            {"GUNICORN_CMD_ARGS": "--workers 2"},
        ):
            with self.subTest(bad_env=bad_env):
                proc = _run_startup_check(_base_prod_env(BACKEND_SERVICE_ROLE="qa", **bad_env))
                self.assertNotEqual(proc.returncode, 0)

    def test_validation_not_applied_to_web_migrate_or_dev_settings(self):
        # backend-web / backend-migrate omit BACKEND_SERVICE_ROLE=qa.
        proc_web = _run_startup_check(
            _base_prod_env(
                QA_MAX_CONCURRENT="4",
                QA_MAX_WAITING="4",
                QA_GUNICORN_THREADS="2",
                WEB_CONCURRENCY="3",
            )
        )
        self.assertEqual(proc_web.returncode, 0, msg=proc_web.stderr)

        # Development config.settings is unaffected even when QA_GUNICORN_THREADS is invalidly low.
        proc_dev = _run_startup_check(
            _base_prod_env(
                DJANGO_SETTINGS_MODULE="config.settings",
                QA_MAX_CONCURRENT="4",
                QA_MAX_WAITING="4",
                QA_GUNICORN_THREADS="2",
            )
        )
        self.assertEqual(proc_dev.returncode, 0, msg=proc_dev.stderr)
