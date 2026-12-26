import io
import json
import unittest
from unittest import mock

import scripts.ci.runpod_provision as provision_module
from scripts.ci.runpod_client import (
    AssignedGpuError,
    CreateResult,
    PermanentRunPodError,
    RetryableRunPodError,
)
from scripts.ci.runpod_provision import (
    PodLeakError,
    PodState,
    _pod_state_checker,
    ProvisionExhaustedError,
    _pod_api,
    _pod_log_reader,
    parse_cost_per_hr,
    provision,
)

CONFIG = {
    "max_provision_attempts": 3,
    "startup_timeout_seconds": 100,
    "startup_poll_seconds": 1,
}

PLAN = [
    ("price-0.44-NVIDIA A40", ["NVIDIA A40"]),
    ("price-0.69-NVIDIA GeForce RTX 4090", ["NVIDIA GeForce RTX 4090"]),
    ("cost-preferred", ["NVIDIA RTX A4000", "NVIDIA A40"]),
    ("premium", ["NVIDIA L40S"]),
]


def live(status: str = "RUNNING") -> PodState:
    return PodState(status=status, has_runtime=True)


def created(pod_id: str, gpu: str, tier: str, cost: float = 0.44) -> CreateResult:
    return CreateResult(
        pod_id=pod_id,
        gpu_type_id=gpu,
        gpu_tier=tier,
        body=json.dumps({"id": pod_id, "cost": cost}).encode(),
    )


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class ParseCostTests(unittest.TestCase):
    def test_reads_v2_hourly_cost(self) -> None:
        body = json.dumps({"cost": 0.5}).encode()
        self.assertEqual(parse_cost_per_hr(body), 0.5)

    def test_missing_or_invalid_cost_is_none(self) -> None:
        self.assertIsNone(parse_cost_per_hr(b"{}"))
        self.assertIsNone(parse_cost_per_hr(b"not json"))
        self.assertIsNone(parse_cost_per_hr(json.dumps({"cost": True}).encode()))


class ProvisionTests(unittest.TestCase):
    def test_first_candidate_accepted_when_runner_comes_online(self) -> None:
        clock = Clock()
        online_after = {"count": 3}

        def runner_online(label: str, **kwargs) -> bool:
            online_after["count"] -= 1
            return online_after["count"] <= 0

        deleted: list[str] = []
        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=lambda label: f"jit-{label}",
            create=lambda req, jit: created("pod-1", "NVIDIA A40", req.tier_name),
            runner_online=runner_online,
            pod_status=lambda pod_id, **kwargs: live(),
            delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.pod_id, "pod-1")
        self.assertEqual(result.gpu_tier, "price-0.44-NVIDIA A40")
        self.assertEqual(result.cost_per_hr, 0.44)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(deleted, [])

    def test_smoke_failure_deletes_pod_and_tries_next_candidate(self) -> None:
        clock = Clock()
        pods = iter(
            [
                created("pod-bad", "NVIDIA A40", "price-0.44-NVIDIA A40"),
                created("pod-good", "NVIDIA GeForce RTX 4090", "x", cost=0.69),
            ]
        )
        statuses = {"pod-bad": "EXITED", "pod-good": "RUNNING"}
        accepted = {"pod-good"}
        deleted: list[str] = []
        published: list[str] = []
        current: dict[str, str] = {}

        def create(req, jit):
            pod = next(pods)
            current["id"] = pod.pod_id
            return pod

        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=lambda label: f"jit-{label}",
            create=create,
            runner_online=lambda label, **kwargs: current["id"] in accepted,
            pod_status=lambda pod_id, **kwargs: live(statuses[pod_id]),
            delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
            publish_pod_id=published.append,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.pod_id, "pod-good")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(deleted, ["pod-bad"])
        self.assertEqual(published, ["pod-bad", "pod-good"])

    def test_startup_timeout_deletes_pod(self) -> None:
        clock = Clock()
        deleted: list[str] = []
        with self.assertRaises(ProvisionExhaustedError):
            provision(
                {**CONFIG, "max_provision_attempts": 1},
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=lambda req, jit: created(
                    "pod-slow", "NVIDIA A40", req.tier_name
                ),
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: live(),
                delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(deleted, ["pod-slow"])

    def test_capacity_failures_move_to_next_candidate_without_pods(self) -> None:
        clock = Clock()
        calls: list[str] = []

        def create(req, jit):
            calls.append(req.tier_name)
            if len(calls) < 3:
                raise RetryableRunPodError("RunPod capacity unavailable")
            return created("pod-3", "NVIDIA RTX A4000", req.tier_name)

        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=lambda label: f"jit-{label}",
            create=create,
            runner_online=lambda label, **kwargs: True,
            pod_status=lambda pod_id, **kwargs: live(),
            delete_pod=lambda pod_id: self.fail("no pod to delete"),
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.attempts, 3)
        self.assertEqual(calls, [name for name, _ in PLAN[:3]])

    def test_each_attempt_mints_a_fresh_label_and_jit_config(self) -> None:
        clock = Clock()
        pods = iter(
            [
                created("pod-bad", "NVIDIA A40", "a"),
                created("pod-good", "NVIDIA GeForce RTX 4090", "b"),
            ]
        )
        statuses = {"pod-bad": "EXITED", "pod-good": "RUNNING"}
        minted: list[str] = []
        jits: list[str] = []
        waited: list[str] = []

        def mint_runner(label: str) -> str:
            minted.append(label)
            return f"jit-{label}"

        def runner_online(label: str, **kwargs) -> bool:
            waited.append(label)
            return label == "runpod-1-1-c2"

        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=mint_runner,
            create=lambda req, jit: (jits.append(jit), next(pods))[1],
            runner_online=runner_online,
            pod_status=lambda pod_id, **kwargs: live(statuses[pod_id]),
            delete_pod=lambda pod_id: True,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.runner_label, "runpod-1-1-c2")
        self.assertEqual(minted, ["runpod-1-1-c1", "runpod-1-1-c2"])
        self.assertEqual(jits, ["jit-runpod-1-1-c1", "jit-runpod-1-1-c2"])
        # The wait for attempt 2 must never look at attempt 1's label.
        self.assertNotIn("runpod-1-1-c1", waited)

    def test_unverifiable_gpu_pod_is_published_deleted_and_skipped(self) -> None:
        clock = Clock()
        deleted: list[str] = []
        published: list[str] = []
        calls = {"n": 0}

        def create(req, jit):
            calls["n"] += 1
            if calls["n"] == 1:
                raise AssignedGpuError(
                    "RunPod assigned GPU outside selected tier",
                    created("pod-rogue", "NVIDIA H100 PCIe", req.tier_name),
                )
            return created("pod-ok", "NVIDIA GeForce RTX 4090", req.tier_name)

        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=lambda label: f"jit-{label}",
            create=create,
            runner_online=lambda label, **kwargs: True,
            pod_status=lambda pod_id, **kwargs: live(),
            delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
            publish_pod_id=published.append,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.pod_id, "pod-ok")
        self.assertEqual(deleted, ["pod-rogue"])
        self.assertEqual(published, ["pod-rogue", "pod-ok"])

    def test_unconfirmed_deletion_stops_creating_more_pods(self) -> None:
        clock = Clock()
        calls = {"n": 0}

        def create(req, jit):
            calls["n"] += 1
            return created("pod-stuck", "NVIDIA A40", req.tier_name)

        with self.assertRaises(PodLeakError):
            provision(
                CONFIG,
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=create,
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: live("EXITED"),
                delete_pod=lambda pod_id: False,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(calls["n"], 1)

    def test_stale_online_runner_does_not_accept_a_dead_pod(self) -> None:
        clock = Clock()
        pods = iter(
            [
                created("pod-dead", "NVIDIA A40", "price-0.44-NVIDIA A40"),
                created("pod-live", "NVIDIA GeForce RTX 4090", "x", cost=0.69),
            ]
        )
        statuses = {"pod-dead": "EXITED", "pod-live": "RUNNING"}
        deleted: list[str] = []

        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=lambda label: f"jit-{label}",
            create=lambda req, jit: next(pods),
            # The runner registry reports online the whole time (stale or
            # died-after-registering record); the dead pod must still be
            # rejected.
            runner_online=lambda label, **kwargs: True,
            pod_status=lambda pod_id, **kwargs: live(statuses[pod_id]),
            delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.pod_id, "pod-live")
        self.assertEqual(deleted, ["pod-dead"])

    def test_container_stop_is_detected_without_status_change(self) -> None:
        """Runtime loss is checked even if the lifecycle status observation lags."""

        clock = Clock()
        states = iter(
            [
                PodState(status="RUNNING", has_runtime=True),
                PodState(status="RUNNING", has_runtime=False),
            ]
        )
        deleted: list[str] = []
        with self.assertRaises(ProvisionExhaustedError) as caught:
            provision(
                {**CONFIG, "max_provision_attempts": 1},
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=lambda req, jit: created(
                    "pod-dead", "NVIDIA A40", req.tier_name
                ),
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: next(states),
                delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(deleted, ["pod-dead"])
        self.assertIn("container stopped", str(caught.exception))
        # Detected on the second poll, long before the startup timeout.
        self.assertLess(clock.now, CONFIG["startup_timeout_seconds"])

    def test_boot_phase_null_runtime_is_not_treated_as_death(self) -> None:
        clock = Clock()
        boot = {"polls": 0}

        def pod_status(pod_id: str, **kwargs) -> PodState:
            boot["polls"] += 1
            # Image pull phase: runtime not yet present.
            return PodState(status="RUNNING", has_runtime=boot["polls"] > 3)

        result = provision(
            CONFIG,
            PLAN,
            label_prefix="runpod-1-1",
            mint_runner=lambda label: f"jit-{label}",
            create=lambda req, jit: created("pod-boot", "NVIDIA A40", req.tier_name),
            runner_online=lambda label, **kwargs: boot["polls"] > 5,
            pod_status=pod_status,
            delete_pod=lambda pod_id: self.fail("healthy pod must not be deleted"),
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result.pod_id, "pod-boot")

    def test_keep_failed_pods_skips_deletion_and_reports_ids(self) -> None:
        clock = Clock()
        with self.assertRaises(ProvisionExhaustedError) as caught:
            provision(
                {**CONFIG, "max_provision_attempts": 1},
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=lambda req, jit: created(
                    "pod-debug", "NVIDIA A40", req.tier_name
                ),
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: live("EXITED"),
                delete_pod=lambda pod_id: self.fail("debug mode must not delete"),
                keep_failed_pods=True,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertIn("kept debug pods: pod-debug", str(caught.exception))

    def test_exhaustion_is_explicit_and_bounded(self) -> None:
        clock = Clock()
        calls: list[str] = []

        def create(req, jit):
            calls.append(req.tier_name)
            raise RetryableRunPodError("RunPod capacity unavailable")

        with self.assertRaises(ProvisionExhaustedError) as caught:
            provision(
                CONFIG,
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=create,
                runner_online=lambda label, **kwargs: True,
                pod_status=lambda pod_id, **kwargs: live(),
                delete_pod=lambda pod_id: True,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(len(calls), CONFIG["max_provision_attempts"])
        self.assertIn("capacity unavailable", str(caught.exception))

    def test_consecutive_startup_failures_stop_the_ladder_early(self) -> None:
        """An outage must not pay for every candidate in the plan."""

        clock = Clock()
        created_pods: list[str] = []

        def create(req, jit):
            pod_id = f"pod-{len(created_pods) + 1}"
            created_pods.append(pod_id)
            return created(pod_id, req.tier_name, req.tier_name)

        with self.assertRaises(ProvisionExhaustedError) as caught:
            provision(
                {
                    **CONFIG,
                    "max_provision_attempts": 4,
                    "max_consecutive_startup_failures": 2,
                },
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=create,
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: live(),
                delete_pod=lambda pod_id: True,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(created_pods, ["pod-1", "pod-2"])
        message = str(caught.exception)
        self.assertIn("stopping after 2 consecutive pods", message)
        # The rejected pods' paid time and list-price cost are reported, so a
        # provision outage shows what it cost instead of only failing.
        self.assertIn("2 rejected pod(s)", message)
        self.assertIn("~$0.02", message)

    def test_zero_consecutive_budget_keeps_the_bounded_ladder(self) -> None:
        clock = Clock()
        created_pods: list[str] = []

        def create(req, jit):
            pod_id = f"pod-{len(created_pods) + 1}"
            created_pods.append(pod_id)
            return created(pod_id, req.tier_name, req.tier_name)

        with self.assertRaises(ProvisionExhaustedError) as caught:
            provision(
                {
                    **CONFIG,
                    "max_provision_attempts": 2,
                    "max_consecutive_startup_failures": 0,
                },
                PLAN,
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=create,
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: live(),
                delete_pod=lambda pod_id: True,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(created_pods, ["pod-1", "pod-2"])
        self.assertIn("all 2 bounded provision attempts failed", str(caught.exception))

    def test_create_failure_resets_the_consecutive_startup_counter(self) -> None:
        """A candidate that never created a pod costs nothing, so it must not
        count toward the early stop."""

        clock = Clock()
        tiers: list[str] = []

        def create(req, jit):
            tiers.append(req.tier_name)
            if len(tiers) == 2:
                raise RetryableRunPodError("RunPod capacity unavailable")
            return created(f"pod-{len(tiers)}", "NVIDIA A40", req.tier_name)

        with self.assertRaises(ProvisionExhaustedError) as caught:
            provision(
                {
                    **CONFIG,
                    "max_provision_attempts": 4,
                    "max_consecutive_startup_failures": 2,
                },
                PLAN + [("a100", ["NVIDIA A100 80GB PCIe"])],
                label_prefix="runpod-1-1",
                mint_runner=lambda label: f"jit-{label}",
                create=create,
                runner_online=lambda label, **kwargs: False,
                pod_status=lambda pod_id, **kwargs: live(),
                delete_pod=lambda pod_id: True,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        # Without the reset the second pod failure (attempt 3) would stop the
        # ladder; the fourth attempt proves capacity failures do not count.
        self.assertEqual(len(tiers), 4)
        self.assertIn("stopping after 2 consecutive pods", str(caught.exception))

    def test_rejected_pod_logs_are_printed_with_jit_redacted(self) -> None:
        clock = Clock()
        with mock.patch("sys.stdout", new_callable=io.StringIO) as captured:
            with self.assertRaises(ProvisionExhaustedError):
                provision(
                    {**CONFIG, "max_provision_attempts": 1},
                    PLAN,
                    label_prefix="runpod-1-1",
                    mint_runner=lambda label: f"jit-{label}",
                    create=lambda req, jit: created(
                        "pod-slow", "NVIDIA A40", req.tier_name
                    ),
                    runner_online=lambda label, **kwargs: False,
                    pod_status=lambda pod_id, **kwargs: live(),
                    delete_pod=lambda pod_id: True,
                    pod_logs=lambda pod_id: ["[startup] probe", "jit-runpod-1-1-c1"],
                    monotonic=clock.monotonic,
                    sleep=clock.sleep,
                )
        output = captured.getvalue()
        self.assertIn("pod log: [startup] probe", output)
        self.assertIn("pod log: [REDACTED JIT]", output)
        self.assertNotIn("pod log: jit-runpod-1-1-c1", output)
        self.assertIn("Pod pod-slow state: status=RUNNING runtime=present", output)

    def test_raising_pod_logs_callback_is_non_fatal_and_still_deletes(self) -> None:
        clock = Clock()
        deleted: list[str] = []

        def failing_logs(pod_id: str):
            raise RuntimeError("log backend broke")

        with mock.patch("sys.stdout", new_callable=io.StringIO) as captured:
            with self.assertRaises(ProvisionExhaustedError) as caught:
                provision(
                    {**CONFIG, "max_provision_attempts": 1},
                    PLAN,
                    label_prefix="runpod-1-1",
                    mint_runner=lambda label: f"jit-{label}",
                    create=lambda req, jit: created(
                        "pod-slow", "NVIDIA A40", req.tier_name
                    ),
                    runner_online=lambda label, **kwargs: False,
                    pod_status=lambda pod_id, **kwargs: live(),
                    delete_pod=lambda pod_id: (deleted.append(pod_id), True)[1],
                    pod_logs=failing_logs,
                    monotonic=clock.monotonic,
                    sleep=clock.sleep,
                )
        output = captured.getvalue()
        self.assertIn("Pod pod-slow logs unavailable: RuntimeError", output)
        self.assertEqual(deleted, ["pod-slow"])
        self.assertIn("all 1 bounded provision attempts failed", str(caught.exception))

    def test_rejection_reports_the_paid_estimate_in_dollars(self) -> None:
        clock = Clock()
        with self.assertRaises(ProvisionExhaustedError):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as captured:
                provision(
                    {**CONFIG, "max_provision_attempts": 1},
                    PLAN,
                    label_prefix="runpod-1-1",
                    mint_runner=lambda label: f"jit-{label}",
                    create=lambda req, jit: created(
                        "pod-slow", "NVIDIA A40", req.tier_name, cost=0.44
                    ),
                    runner_online=lambda label, **kwargs: False,
                    pod_status=lambda pod_id, **kwargs: live(),
                    delete_pod=lambda pod_id: True,
                    monotonic=clock.monotonic,
                    sleep=clock.sleep,
                )
        output = captured.getvalue()
        self.assertIn("estimated paid time", output)
        # 100s of startup wait at $0.44/hr.
        self.assertIn("~$0.01", output)


class SelectTiersTests(unittest.TestCase):
    TIERS = [
        ("premium", ("NVIDIA L40S",)),
        ("a100", ("NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-40GB")),
    ]

    def test_tier_name_selects_every_gpu_of_that_tier(self) -> None:
        self.assertEqual(
            provision_module.select_tiers(self.TIERS, "a100"), [self.TIERS[1]]
        )

    def test_gpu_id_selects_only_that_gpu(self) -> None:
        self.assertEqual(
            provision_module.select_tiers(self.TIERS, "NVIDIA A100-SXM4-40GB"),
            [("selected", ("NVIDIA A100-SXM4-40GB",))],
        )

    def test_empty_keeps_all_tiers_and_unknown_is_rejected(self) -> None:
        self.assertEqual(provision_module.select_tiers(self.TIERS, ""), self.TIERS)
        with self.assertRaises(PermanentRunPodError):
            provision_module.select_tiers(self.TIERS, "NVIDIA H100 80GB HBM3")


class PodLogReaderTests(unittest.TestCase):
    def test_parses_sse_lines_and_redacts_the_api_key(self):
        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        body = b'data: {"line": "one key-123"}\n\n: ping\ndata: {"line": "two"}\n'
        with mock.patch.object(
            provision_module.urllib.request,
            "urlopen",
            return_value=FakeResponse(body),
        ):
            lines = _pod_log_reader("https://rest.example/v2/pods", "key-123")("pod-1")
        self.assertEqual(lines, ["one [REDACTED]", "two"])

    def test_http_error_raises_a_sanitized_error_without_the_body(self):
        import urllib.error

        error = urllib.error.HTTPError(
            "https://rest.example/v2/pods/pod-1/logs",
            404,
            "Not Found",
            {"X-Secret-Header": "key-123"},
            io.BytesIO(b"secret body key-123"),
        )
        with mock.patch.object(
            provision_module.urllib.request, "urlopen", side_effect=error
        ):
            with self.assertRaises(provision_module.PodLogsError) as caught:
                _pod_log_reader("https://rest.example/v2/pods", "key-123")("pod-1")
        message = str(caught.exception)
        self.assertEqual(message, "HTTP 404")
        self.assertNotIn("key-123", message)
        self.assertNotIn("secret", message)

    def test_url_error_raises_a_sanitized_error(self):
        import urllib.error

        with mock.patch.object(
            provision_module.urllib.request,
            "urlopen",
            side_effect=urllib.error.URLError("dns failure key-123"),
        ):
            with self.assertRaises(provision_module.PodLogsError) as caught:
                _pod_log_reader("https://rest.example/v2/pods", "key-123")("pod-1")
        self.assertEqual(str(caught.exception), "URLError")
        self.assertNotIn("key-123", str(caught.exception))

    def test_stream_timeout_after_lines_returns_collected_logs(self):
        class TimeoutAfterLines(io.BytesIO):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def read1(self, size):
                self.calls += 1
                if self.calls == 1:
                    return b'data: {"line": "one"}\n'
                raise TimeoutError("read timed out")

        with mock.patch.object(
            provision_module.urllib.request,
            "urlopen",
            return_value=TimeoutAfterLines(),
        ):
            lines = _pod_log_reader("https://rest.example/v2/pods", "key-123")("pod-1")
        self.assertEqual(lines, ["one"])

    def test_stream_timeout_before_any_bytes_is_visible(self):
        class TimeoutBeforeBytes(io.BytesIO):
            def read1(self, size):
                raise TimeoutError("read timed out")

        with mock.patch.object(
            provision_module.urllib.request,
            "urlopen",
            return_value=TimeoutBeforeBytes(),
        ):
            with self.assertRaises(provision_module.PodLogsError) as caught:
                _pod_log_reader("https://rest.example/v2/pods", "key-123")("pod-1")
        self.assertIn("TimeoutError", str(caught.exception))


class PodApiTransportTests(unittest.TestCase):
    def test_transport_errors_are_transient_not_fatal(self) -> None:
        """URLError/timeouts must not escape and abort the provision loop."""

        import urllib.error

        def failing_urlopen(*args, **kwargs):
            raise urllib.error.URLError("dns hiccup")

        delete_pod = _pod_api("https://rest.example/v2/pods", "key")
        pod_status = _pod_state_checker("https://rest.example/v2/pods", "key")
        with (
            mock.patch.object(
                provision_module.urllib.request, "urlopen", failing_urlopen
            ),
            mock.patch.object(provision_module.time, "sleep"),
            mock.patch("sys.stderr", new_callable=io.StringIO),
        ):
            # status: transient -> unknown state (keep waiting), no exception
            state = pod_status("pod-1")
            self.assertIsNone(state.status)
            self.assertIsNone(state.has_runtime)
            # delete: retries then reports unconfirmed -> False, no exception
            self.assertFalse(delete_pod("pod-1"))

    def test_pod_state_reads_status_and_runtime(self) -> None:
        import io

        payloads = iter(
            [
                b'{"status": "RUNNING", "runtime": {"uptime": 12}}',
                b'{"status": "RUNNING", "runtime": null}',
            ]
        )

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            status = 200
            headers = {}

            def __exit__(self, *args):
                return False

        pod_status = _pod_state_checker("https://rest.example/v2/pods", "key")
        with mock.patch.object(
            provision_module.urllib.request,
            "urlopen",
            lambda *a, **k: FakeResponse(next(payloads)),
        ):
            first = pod_status("pod-1")
            self.assertEqual(first, PodState(status="RUNNING", has_runtime=True))
            second = pod_status("pod-1")
            self.assertEqual(second, PodState(status="RUNNING", has_runtime=False))


class RunnerRegistryTests(unittest.TestCase):
    def test_finds_new_online_runner_beyond_first_organization_page(self):
        from urllib.parse import parse_qs, urlsplit
        from scripts.ci.runpod_provision import _runner_online_checker

        label = "runpod-123-2-c1"
        runners = [
            {"name": f"old-{i}", "status": "offline", "labels": []}
            for i in range(188)
        ] + [{"name": label, "status": "online", "labels": [{"name": label}]}]
        requests = []

        def registry(request, *, timeout):
            requests.append(request)
            query = parse_qs(urlsplit(request.full_url).query)
            name = query.get("name", [None])[0]
            selected = [runner for runner in runners if runner["name"] == name] if name else runners[:100]
            return io.BytesIO(json.dumps({"total_count": len(selected) if name else len(runners),
                                          "runners": selected}).encode())

        with mock.patch.object(provision_module.urllib.request, "urlopen", registry):
            self.assertTrue(_runner_online_checker("fixture-key", "org")(label))
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].get_header("Authorization"), "Bearer fixture-key")
        self.assertEqual(parse_qs(urlsplit(requests[0].full_url).query),
                         {"name": [label], "per_page": ["100"]})

    def test_name_filter_encodes_special_characters(self):
        from urllib.parse import parse_qs, urlsplit
        from scripts.ci.runpod_provision import _runner_online_checker

        label = "runner /+?&name=other"
        with mock.patch.object(provision_module.urllib.request, "urlopen",
                               return_value=io.BytesIO(b'{"runners": []}')) as request:
            self.assertFalse(_runner_online_checker("key", "org")(label))
        self.assertEqual(parse_qs(urlsplit(request.call_args.args[0].full_url).query)["name"], [label])

    def test_requires_same_name_label_and_online_status(self):
        from scripts.ci.runpod_provision import _runner_online_checker

        for runner in (
            {"name": "target", "status": "offline", "labels": [{"name": "target"}]},
            {"name": "other", "status": "online", "labels": [{"name": "target"}]},
            {"name": "target", "status": "online", "labels": [{"name": "other"}]},
        ):
            with self.subTest(runner=runner), mock.patch.object(
                provision_module.urllib.request, "urlopen",
                return_value=io.BytesIO(json.dumps({"runners": [runner]}).encode()),
            ):
                self.assertFalse(_runner_online_checker("key", "org")("target"))

    def test_expired_startup_budget_never_queries_registry(self):
        from scripts.ci.runpod_provision import _runner_online_checker

        with mock.patch.object(provision_module.time, "monotonic", return_value=10), mock.patch.object(
            provision_module.urllib.request, "urlopen",
        ) as request:
            self.assertFalse(_runner_online_checker("key", "org")("target", deadline=10))
        request.assert_not_called()

    def test_request_timeout_stays_within_startup_budget(self):
        from scripts.ci.runpod_provision import _runner_online_checker

        with mock.patch.object(provision_module.time, "monotonic", return_value=10), mock.patch.object(
            provision_module.urllib.request, "urlopen", return_value=io.BytesIO(b'{"runners": []}'),
        ) as request:
            self.assertFalse(_runner_online_checker("key", "org")("target", deadline=13))
        self.assertEqual(request.call_args.kwargs["timeout"], 3)

    def test_registry_transport_failure_keeps_waiting(self):
        from scripts.ci.runpod_provision import _runner_online_checker
        import urllib.error

        with mock.patch.object(provision_module.urllib.request, "urlopen",
                               side_effect=urllib.error.URLError("unavailable")):
            self.assertFalse(_runner_online_checker("key", "org")("target"))


if __name__ == "__main__":
    unittest.main()
